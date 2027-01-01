"""Unified pipeline runner: validate, prepare/resume, execute Lego blocks, and seal receipt."""

from __future__ import annotations

import contextlib
import inspect
import itertools
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.audit.shipgate import GateVerdict, evaluate_harness_ship_gate
from actuator.audit.spend import spend_scope
from actuator.data.quality import strings
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HARNESS_VERSIONS_ENV
from actuator.io.safe_tree import copy_tree_resolved_safe, seal_tree
from actuator.recipes import stages
from actuator.recipes.blocks.weights import kept_record
from actuator.recipes.contracts import StepContext
from actuator.recipes.hardware import detect
from actuator.recipes.pipeline import state, types as flow, validate as _check
from actuator.recipes.registry import get_block_executor
from actuator.recipes.schema import load_recipe_or_pipeline, moves_base
from actuator.recipes.stages import PipelineRecipe, StepSpec

RECIPE_FILES = (flow.PIPELINE_RECIPE_FILE, "steps_pipeline.yaml")
ROLLOUT_KINDS = ("qualify", "harness_refine", "coopt", "eval_harness")
COMPOSE_KINDS = ("lora_soup", "super_adapter")
_LOCAL_SERVER = "http://127.0.0.1:8000"
_DELIVERY_DIRS = {"adapter": flow.EXPORT_ADAPTER_DIR, "merged": "export-native"}
_BACKING = (
    "verdict.json",
    "manifest.json",
    "patch_metadata.json",
    "adapter_config.json",
    "adapter_composition.json",
)
_DATA_KINDS = (
    "task_synth",
    "acl_filter",
    "company_brain",
    "verifier_hygiene",
    "qualify",
)
_SOURCES = ("dataset", "traces", "source")
_EVALS_THAT_JUDGE = ("eval_safety", "eval_epistemic", "eval_quantized", "eval_heldout")


def run_pipeline_recipe(
    pipeline: PipelineRecipe | str | Path, **options: Any
) -> flow.PipelineResult:
    """Run a ``steps:`` recipe: execute each enabled step's registered block in order."""
    raw = {k: os.fsdecode(v) if isinstance(v, os.PathLike) else v for k, v in options.items()}
    opts = state.Options(**raw)
    loaded = load_recipe_or_pipeline(pipeline)
    planned = flow.run_folder(
        loaded.report if opts.out_dir is None else opts.out_dir, opts.new_run_id
    )
    source = Path(opts.resume_from or planned) if opts.resume else None
    if source is not None and not opts.dry_run:
        saved = source / state.OPTIONS_FILE
        found = flow.read_digested(saved) if saved.is_file() else {}
        if found is None:
            raise ActuatorRefusal(f"The saved options in {saved} were changed.", code="refused")
        for name, value in found.items():
            if name in state.SAVED_OPTIONS and not getattr(opts, name):
                setattr(opts, name, value)
    run = state.Run(loaded, list(loaded.enabled_steps()), planned, opts, resume_from=source)
    if not opts.dry_run:
        from actuator.runtime.launch import ensure_persistent_compile_caches

        ensure_persistent_compile_caches()
    for advice in _check.check_pipeline(run):
        if opts.verbose:
            print(f"[actuator] advisory: {advice}")
    if opts.dry_run:
        return flow.PipelineResult(planned, "dry_run", None, None, flow.EXIT_OK, None)
    pins = loaded.harness_versions
    with contextlib.suppress(TypeError, ValueError):
        pins = pins and {**json.loads(os.environ.get(HARNESS_VERSIONS_ENV) or "{}"), **pins}
    with contextlib.ExitStack() as stack:
        stack.enter_context(flow.using(planned))
        env_pins = {HARNESS_VERSIONS_ENV: json.dumps(pins) if pins else None}
        stack.enter_context(flow.scoped_env(**env_pins))
        run.vllm = _shared_server(stack, run)
        _prepare_run_dir(run)
        ledger = stack.enter_context(spend_scope(_budget(run), planned))
        run.effort, budgets = _check.training_plan(run)
        done = run.restore(source) if source else 0
        flow.write_json(run.dir / state.STEPS_FILE, run.status)
        began = time.perf_counter()
        for index, step in enumerate(run.steps[done:], done):
            if (run.dir / flow.STOP_FILE).exists() or (run.dir / ".stop").exists():
                why = "Stopped at step boundary as requested."
                run.mark_rest(index, "stopped", why, "stop requested")
                break
            if run.opts.verbose:
                print(f"[actuator] step {step.id} ({step.kind}) starting")
            outcome = _invoke_block(run, step, run.begin(index))
            run.finish(outcome)
            if outcome.status == "failed":
                gated = outcome.gate is not None and outcome.gate.blocks_export
                why = f"Skipped because {'strict-gate ' if gated else ''}step {step.id!r} failed."
                run.mark_rest(index + 1, "skipped", why, f"skipped after {step.id} failed")
                break
        return _seal(run, budgets, began, ledger)


def run_steps_pipeline(
    pipeline: PipelineRecipe, *, allow_hub: bool | None = None, **options: Any
) -> flow.PipelineResult:
    online = not options.get("dry_run") if allow_hub is None else allow_hub
    with flow.scoped_env(HF_HUB_OFFLINE=None if online else "1"):
        return run_pipeline_recipe(with_choices(pipeline, options), **options)


def with_choices(recipe: PipelineRecipe, options: Mapping[str, Any]) -> PipelineRecipe:
    def picked(*names: str) -> dict[str, str]:
        chosen: dict[str, str] = {}
        for k in names:
            v = str(options.get(k) or "").strip()
            if v:
                chosen[k] = v
        return chosen

    data = picked("model", "calibration_data", "eval_data")
    reflects = picked("reflection_model", "reflection_api_base")
    cal = data.get("calibration_data")
    steps = []
    for step in recipe.steps:
        choices: dict[str, Any] = {}
        if cal and step.kind in (
            "quantize",
            "prune_moe",
            "recover_eora",
            "calibrate_sparse_attention",
        ):
            choices["calibration_data"] = cal
        elif cal and step.kind in stages.TRAINING_RECIPE_KINDS and not step.asked("dataset"):
            choices["dataset"] = cal
        if "eval_data" in data and step.kind in _EVALS_THAT_JUDGE:
            choices["data"] = data["eval_data"]
        if options.get("export_anyway") and step.kind in ("export", "quantize"):
            choices["export_anyway"] = True
        cfg = dict(step.config)
        if step.kind in stages.REFLECT_KINDS and reflects:
            if "reflection_model" in reflects:
                cfg.pop("reflection_api_base", None)
            choices |= reflects
        steps.append(step.told(cfg | choices) if choices else step)
    return recipe.model_copy(update={"steps": tuple(steps), **data})


def _budget(run: state.Run) -> Any:
    limits = {}
    for key, pick in (("max_cost_usd", min), ("gpu_hourly_usd", max)):
        own = getattr(run.pipeline.budget, key, None)
        named = [float(v) for v in (s.asked(key) for s in run.steps) if v is not None]
        limits[key] = pick(named, default=None) if own is None else own
    return SimpleNamespace(budget=SimpleNamespace(**limits))


def _invoke_block(run: state.Run, step: StepSpec, out: Path) -> state.Outcome:
    executor = get_block_executor(step.kind)
    if "ctx" in inspect.signature(executor).parameters:
        return executor(step.options, out, ctx=StepContext(run, step, step.inputs))
    return executor(run, step, out)


def _pos_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _max_rank_with_pattern(base: int, pattern: Any) -> int:
    if not isinstance(pattern, Mapping):
        return base
    return max((base, *map(_pos_int, pattern.values())))


def _adapter_dir_rank(path: Any) -> int:
    if not isinstance(path, (str, Path)) or not str(path).strip():
        return 0
    cfg = flow.read_json(Path(str(path)).expanduser() / "adapter_config.json")
    return (
        _max_rank_with_pattern(_pos_int(cfg.get("r")), cfg.get("rank_pattern"))
        if isinstance(cfg, Mapping)
        else 0
    )


def _combined_rank(part_ranks: Sequence[int], method: Any, target: Any) -> int:
    if not part_ranks:
        return 0
    if str(method or "cat").strip().lower() == "svd":
        return _pos_int(target) or max(part_ranks)
    return sum(part_ranks)


def _pipeline_max_lora_rank(steps: Sequence[StepSpec]) -> int:
    """Compute vLLM ``max_lora_rank`` across training, composed, and pre-existing adapters."""
    from actuator.runtime.vllm_server import round_vllm_lora_rank

    ranks: list[int] = []
    step_rank: dict[str, int] = {}
    skip_keys = {"split", "qualified_split", "dataset", "data", "quarantine"}
    skip_arts = {"split", "qualified_split", "verdict", "quarantine_report"}
    for s in steps:
        explicit = _pos_int(s.config.get("max_lora_rank"))
        if explicit:
            ranks.append(explicit)
        r = _pos_int(s.asked("lora.r") or s.asked("r") or s.asked("lora_r"))
        if r:
            r = _max_rank_with_pattern(r, s.asked("lora_args.rank_pattern"))
            init = s.asked("lora_args.init_lora_weights") or s.asked("init_lora_weights")
            step_rank[s.id] = r * 2 if moves_base(init) else r
            ranks.append(step_rank[s.id])
        elif s.kind in stages.TRAINING_RECIPE_KINDS and not (
            s.recipe and "lora" in s.recipe and s.recipe["lora"] is None
        ):
            step_rank.setdefault(s.id, 16)
        init_r = _adapter_dir_rank(
            s.asked("transform.init_adapter_path") or s.asked("init_adapter_path")
        )
        uni = s.asked("transform.uni_mopd_init_adapters")
        uni_r = (
            _combined_rank(
                [rk for rk in map(_adapter_dir_rank, uni) if rk],
                s.asked("transform.uni_mopd_merge_method") or "svd",
                s.asked("transform.uni_mopd_target_rank"),
            )
            if isinstance(uni, (list, tuple))
            else 0
        )
        for extra in (init_r, uni_r):
            if extra:
                step_rank[s.id] = max(step_rank.get(s.id, 0), extra)
                ranks.append(extra)
        if s.kind in COMPOSE_KINDS:
            parts: list[int] = []
            for key, ref in s.inputs.items():
                if state.key_of(key) in skip_keys:
                    continue
                parsed = stages.parse_step_input_ref(ref)
                if parsed and parsed[0] == "step":
                    if parsed[2] not in skip_arts:
                        parts.append(step_rank.get(str(parsed[1]), 16))
                elif rk := _adapter_dir_rank(parsed[1] if parsed else ref):
                    parts.append(rk)
            if not parts and isinstance(s.config.get("adapters"), (list, tuple)):
                parts = [rk for rk in map(_adapter_dir_rank, s.config["adapters"]) if rk]
            joined = _combined_rank(
                parts,
                s.config.get("method") or s.config.get("combination_type") or "cat",
                s.config.get("svd_rank"),
            )
            if joined:
                step_rank[s.id] = joined
                ranks.append(joined)
        else:
            lit_refs = [
                parsed[1] if parsed else ref
                for key, ref in s.inputs.items()
                if state.key_of(key) not in skip_keys
                and not ((parsed := stages.parse_step_input_ref(ref)) and parsed[0] == "step")
            ]
            for cfg_key in ("adapter", "adapters"):
                val = s.config.get(cfg_key)
                lit_refs.extend(val if isinstance(val, (list, tuple)) else ([val] if val else []))
            ranks.extend(rk for rk in map(_adapter_dir_rank, lit_refs) if rk)
    return round_vllm_lora_rank(max(ranks, default=16), min_rank=8)


def _shared_server(stack: contextlib.ExitStack, run: state.Run) -> str | None:
    steps = run.steps
    base = run.pipeline.model
    trains = [s for s in steps if s.kind in (*stages.TRAINING_RECIPE_KINDS, "coopt")]
    modes = {
        state.key_of(s.asked(k))
        for s in trains
        if s.kind != "mopd"
        for k in ("execution_mode", "vllm_mode")
    }
    shared = bool(modes & {"shared_vllm_async", "async"})
    plays = any(s.kind in ROLLOUT_KINDS or tunes_on_tasks(s) for s in steps)
    rollouts = plays and run.opts.rollout_runner is None
    urls = (run.opts.llm_url, *(s.config.get("llm_url") for s in steps))
    url = next((str(u).strip() for u in urls if u), os.environ.get("ACTUATOR_LLM_URL"))
    asks = (s for s in steps if s.kind in (*ROLLOUT_KINDS, *COMPOSE_KINDS))
    models = list(
        dict.fromkeys(filter(None, (str(s.asked("model") or base or "").strip() for s in asks)))
    )
    why = ""
    if rollouts and (url or not shared):
        adapters = bool(trains)
        for s in steps:
            if not adapters:
                refs = (stages.parse_step_input_ref(r) for r in s.inputs.values())
                named = (*s.inputs, *(str(r[2]) for r in refs if r and r[0] == "step"))
                if (
                    s.kind in COMPOSE_KINDS
                    or s.config.get("adapters")
                    or any(n.startswith("adapter") for n in named)
                ):
                    adapters = True
        url, why = find_model_server(models, url, adapters=adapters)
    if url or not (rollouts or (shared and base and detect().kind == "cuda")):
        return None
    opts: dict[str, Any] = {
        "max_lora_rank": _pipeline_max_lora_rank(steps),
        "enable_sleep_mode": "sleep_wake_1gpu" in modes and not shared,
    }
    for key, opt, cast in (
        ("vllm_gpu_memory_utilization", "gpu_memory_utilization", float),
        ("vllm_max_model_length", "max_model_len", int),
        ("vllm_tool_call_parser", "tool_call_parser", None),
    ):
        found = next((v for v in (s.asked(key) for s in steps) if v is not None), None)
        if found:
            opts[opt] = cast(found) if cast is not None else found
    return start_model_server(stack, base or "".join(models[:1]), why, **opts)


def find_model_server(
    models: Sequence[str], asked: str | None = None, *, adapters: bool = False
) -> tuple[str | None, str]:
    target = asked or _LOCAL_SERVER
    if asked and not flow._is_llm_endpoint_reachable(asked):
        hint = "Start one there (vLLM, Ollama, llama-server or an MLX server)."
        raise ActuatorRefusal(f"No model server answers at {asked!r}. {hint} Nothing was run.")
    entries = flow._served_models(target) if (models or not asked) else []
    if entries is None:
        if asked:
            print(f"[actuator] note: server at {asked} did not list models.", file=sys.stderr)
        return (asked, "") if asked else (None, "")
    missing = [n for n in models if not flow._serves_model(entries, n)]
    if missing:
        listed = flow._listed_model_ids(entries)
        if asked:
            msg = f"Server at {asked} serves {listed}, not {missing[0]}. Nothing was run."
            raise ActuatorRefusal(msg, code="refused", facts={"url": asked, "model": missing[0]})
        wanted = ", ".join(models) or "the run's model"
        return None, f"The server at {_LOCAL_SERVER} serves {listed}, not {wanted}."
    if asked:
        return asked, ""
    if adapters:
        return None, f"The server at {_LOCAL_SERVER} is not ours to load a trained adapter into."
    wanted = ", ".join(models) or "the run's model"
    msg = f"[actuator] Using the model server at {_LOCAL_SERVER}, which serves {wanted}."
    print(msg, file=sys.stderr, flush=True)
    return f"{_LOCAL_SERVER}/v1", ""


def start_model_server(
    stack: contextlib.ExitStack, model: str, why: str = "", **settings: Any
) -> str:
    from actuator.runtime.launch import managed_vllm_server

    why = why or f"No OpenAI-compatible model server answers at {_LOCAL_SERVER}/v1."
    how = f"Start one that serves {model or 'the run model'} and set ACTUATOR_LLM_URL."
    if not model or detect().kind != "cuda":
        only = "Actuator starts its own only for a named model on an NVIDIA graphics card."
        raise ActuatorRefusal(f"{why} {only} {how} Nothing was run.")
    try:
        url = stack.enter_context(managed_vllm_server(model, **settings))
    except Exception as exc:
        err = str(exc).rstrip(".")
        raise ActuatorRefusal(
            f"{why} Starting a vLLM server failed: {err}. {how} Nothing was run."
        ) from exc
    return flow.VllmControl(url).base_url


def tunes_on_tasks(step: StepSpec) -> bool:
    return step.kind in COMPOSE_KINDS and step.config.get("tune_weights_on_dev") is True


def pipeline_run_is_finished(run_dir: Path) -> bool:
    doc = flow.read_json(run_dir / "receipt.json")
    if doc is None:
        return False
    steps = doc.get("pipeline_steps")
    if not isinstance(steps, list) or not steps:
        return True
    status = str((doc.get("ship_gate") or {}).get("status") or "").strip().lower()
    return status not in ("stopped", "failed") and all(
        isinstance(s, Mapping) and s.get("status") == "ok" for s in steps
    )


def _resumes_in_place(run: state.Run) -> bool:
    source = run.resume_from
    if source is None:
        return False
    if pipeline_run_is_finished(source):
        raise ActuatorRefusal(
            f"The pipeline in {source} already finished. Use --overwrite to start over. Nothing was run."
        )
    saved = next((source / name for name in RECIPE_FILES if (source / name).is_file()), None)
    prior = stages.load_pipeline_document(saved).model if saved else None
    if prior and run.pipeline.model and state.same_ref(prior) != state.same_ref(run.pipeline.model):
        raise ActuatorRefusal(
            f"Cannot resume {source}: it trains {prior!r}, not {run.pipeline.model!r}.",
            code="compat_conflict",
        )
    overlap = flow._paths_overlap(run.dir, source)
    if overlap == "is the same path as":
        if run.opts.overwrite:
            raise ActuatorRefusal("Give --resume or --overwrite.", code="compat_conflict")
        return True
    if overlap is not None:
        raise ActuatorRefusal(
            f"Cannot resume from {source}: {run.dir} {overlap} it. Choose another --out.",
            code="refused",
            facts={"out": str(run.dir.resolve()), "resume_from": str(source.resolve())},
        )
    return False


def _prepare_run_dir(run: state.Run) -> None:
    target = run.dir
    opts = run.opts
    options = target / state.OPTIONS_FILE
    if not _resumes_in_place(run):
        if opts.overwrite:
            flow.refuse_overwrite_input_overlap(target, run.pipeline)
        own = (
            *RECIPE_FILES,
            "steps",
            state.STEPS_FILE,
            options.name,
            f"{options.name}.sha256",
            "spend.json",
            "checkpoints",
            state.TRY_FILE,
        )
        flow.claim_run_dir(target, overwrite=opts.overwrite, also=own)
        if run.resume_from and (run.resume_from / "spend.json").is_file():
            shutil.copy2(run.resume_from / "spend.json", target / "spend.json")
        (target / flow.PHASES_FILE).write_text("", encoding="utf-8")
    for file in (flow.REFUSED_FILE, flow.STOP_FILE, ".stop"):
        (target / file).unlink(missing_ok=True)
    if not any((target / name).is_file() for name in RECIPE_FILES):
        body = run.pipeline.model_dump(mode="json", exclude_none=True, exclude={"source"})
        flow.write_yaml(target / flow.PIPELINE_RECIPE_FILE, body)
    given = {k: getattr(opts, k) for k in state.SAVED_OPTIONS if getattr(opts, k) is not None}
    flow.write_digested(options, given)


def _delivery(run: state.Run, aborted: bool) -> tuple[StepSpec, state.Artifact | None]:
    step, wanted = run.pipeline.delivery_target()
    made = [a for a in run.made if a.step_id == step.id]
    if not made and run.pipeline.deliver is None:
        return step, next(reversed(run.made), None)
    kinds = state.kinds_named(state.key_of(wanted)) if wanted else ()
    found = run.of_step(step.id, kinds) if wanted else next(reversed(made), None)
    if found is None and not aborted:
        have = ", ".join(a.kind for a in made) or "nothing"
        raise flow.refusal(step, f"made {have}, not the {wanted or 'result'} to deliver.")
    pair = [a.kind for a in made if a.kind == "adapter" or getattr(a.obj, "promoted", False)]
    if step.kind == "coopt" and not wanted and len(pair) == 2:
        packed = StepSpec(
            id=step.id,
            kind="bundle",
            inputs={k: f"${step.id}.{k}" for k in pair},
            acl_scope=run.scope(step),
        )
        found = _invoke_block(run, packed, run.dir / "steps" / step.id).made[0]
    return step, found


def _covering(run: state.Run, delivered: state.Artifact | None) -> tuple[Any | None, Any | None]:
    parts = (delivered.holds or (delivered.key,)) if delivered else ()
    shipped = {k for k in parts if k[1] in (*state.MODEL_KINDS, "harness_patch") or not k[0]}
    upstream = run.upstream(*(sid for sid, _ in parts))
    coopts = {a.step_id: a.obj["report"] for a in run.made if a.kind == "coopt_run"}
    mine = upstream & coopts.keys()
    reports = [r for sid, r in coopts.items() if sid in mine] or [*coopts.values()][-1:]
    fell = next((r for r in reports if r.coopt_regressed_vs_baseline), None)
    report = fell or (reports[-1] if reports else None)
    verdicts = [a for a in run.made if a.kind == "verdict" and a.obj is not None]
    exact = [a for a in verdicts if shipped and set(a.scored) == shipped]
    related = [
        a for a in verdicts if a in exact or a.step_id in upstream or run.upstream(a.step_id) & mine
    ]
    gates = {a.key: evaluate_harness_ship_gate(a.obj, strict=True) for a in related}
    blocking = next((a for a in related if gates[a.key].blocks_export), None)
    if blocking is not None:
        return blocking.obj, report
    if not exact and (shipped or (mine and fell is not None)):
        return None, report
    chosen = exact or related
    if chosen:
        return next((a for a in chosen if not gates[a.key].certified), chosen[-1]).obj, report
    return (verdicts[-1].obj if verdicts and not mine else None), report


def _unjudged(run: state.Run, delivered: state.Artifact | None, *, train: bool = False) -> str:
    parts = (delivered.holds or (delivered.key,)) if delivered else ()
    models = {run.origin(k) for k in parts if k[1] in state.MODEL_KINDS or not k[0]}
    for sid, kind in parts:
        if kind in ("adapter", "lora_gguf"):
            models -= run.upstream(sid) - {run.origin((sid, kind))}
    judged = (
        dict(run.train_gates)
        if train
        else {
            a.step_id: run.origin(a.scored[0])
            for a in run.made
            if a.kind == "verdict" and a.step_id in dict(run.gates)
        }
    )
    left = sorted(models - (set(judged) if train else set(judged.values())))
    if left:
        named = ", ".join(map(repr, left))
        if train:
            return f"delivered model from {named} was not evaluated"
        others = [f"{s!r} judged {m!r}" for s, m in judged.items() if m not in models]
        return "; ".join([f"no evaluation judged {named}, which the recipe delivers", *others])
    return (
        "only the model was judged"
        if not train and any(a.key in parts and a.unproven for a in run.made)
        else ""
    )


def _gate(
    run: state.Run, delivered: state.Artifact | None, verdict: Any, report: Any
) -> GateVerdict:
    strict = run.opts.strict_gate
    failed = [r for r in run.results if r.status == "failed"]
    if failed and not (run.gates and all(r.kind in _EVALS_THAT_JUDGE for r in failed)):
        why = f"Pipeline failed on step(s): {', '.join(r.step_id for r in failed)}."
        return state.gate_verdict("failed", "failed", why, blocks_export=True, strict_gate=strict)
    base = None
    if verdict is not None:
        base = _harness_gate(run, verdict)
    elif any(r.status == "stopped" for r in run.results) and not run.gates:
        why = "Pipeline stopped at step boundary as requested; completed steps were preserved."
        return state.gate_verdict("stopped", "stopped", why, strict_gate=strict)
    elif report is not None and report.coopt_regressed_vs_baseline:
        before = float(report.attribution.baseline_score)
        after = float(report.attribution.co_optimized_score)
        why = "Co-optimization regressed vs baseline on held-back test tasks."
        scores = {"reference": before, "final": after, "delta": after - before}
        chk = state.gate_check("coopt:paired_vs_baseline", "regressed", why, **scores)
        ruled = {"blocks_export": strict, "checks": [chk], "strict_gate": strict}
        base = state.gate_verdict("blocked" if strict else "regressed", "regressed", why, **ruled)
    base_gate = (
        _fold_gates(run, run.gates, base, "" if base else _unjudged(run, delivered))
        if run.gates
        else base
    )
    if base_gate is not None:
        if not run.train_gates:
            return base_gate
        folded = _fold_gates(run, run.train_gates, base_gate, "", train=True)
        warn = any("generation_warning" in (g.verdict, g.status) for _, g in run.train_gates)
        verdict = "regressed" if warn or folded.verdict == "regressed" else folded.verdict
        status = (
            "blocked"
            if folded.blocks_export
            else ("regressed" if verdict == "regressed" else folded.status)
        )
        canary_bad = folded.canary_regressed or any(g.canary_regressed for _, g in run.train_gates)
        reason = (
            folded.reason.replace("INCONCLUSIVE —", "REGRESSED —", 1)
            if warn and folded.verdict != "regressed"
            else folded.reason
        )
        return replace(
            folded, status=status, verdict=verdict, reason=reason, canary_regressed=canary_bad
        )
    if run.train_gates:
        gap = _unjudged(run, delivered, train=True)
        return _fold_gates(run, run.train_gates, None, gap, train=True)
    why = "Pipeline completed without a paired harness evaluation step."
    return state.gate_verdict("not_applicable", "not_evaluated", why, strict_gate=strict)


def _harness_gate(run: state.Run, verdict: Any) -> GateVerdict:
    strict = run.opts.strict_gate
    log = {"decision_log_path": run.dir / "decision.tsv", "run_id": run.pipeline.run.id or ""}
    gate = evaluate_harness_ship_gate(verdict, strict=strict, **log)
    reads = float(run.test_reads)
    if reads <= 1:
        return gate
    doubt = f"test split was read {run.test_reads} times (single-read requires <= 1)"
    chk = state.gate_check(
        "harness:test_reads", "indeterminate", doubt, final=reads, delta=reads - 1.0
    )
    ruled = {
        "status": "blocked" if strict else "indeterminate",
        "verdict": "regressed" if gate.verdict == "regressed" else "inconclusive",
        "reason": f"NOT CERTIFIED — {doubt}; {gate.reason}",
        "certified": False,
        "blocks_export": gate.blocks_export or strict,
        "checks": (*gate.checks, chk),
        "override_reason": "",
    }
    return replace(gate, **ruled)


def _fold_gates(
    run: state.Run,
    gates: Sequence[tuple[str, GateVerdict]],
    base: GateVerdict | None,
    gap: str,
    *,
    train: bool = False,
) -> GateVerdict:
    strict = run.opts.strict_gate
    prefix = train and len(gates) > 1
    checks = tuple(
        replace(c, probe=f"{sid}:{c.probe}" if prefix and sid else c.probe)
        for sid, gate in (("", base), *gates)
        if gate
        for c in gate.checks
    )
    down = [(sid, g) for sid, g in gates if "regressed" in (g.verdict, g.status)]
    unclear = down or [(sid, g) for sid, g in gates if not g.certified]
    if not unclear and base is not None:
        return replace(base, checks=checks, strict_gate=strict)
    if not unclear and not gap:
        last = gates[-1][1]
        ok = last.verdict if train and last.verdict in ("improved", "held", "passed") else "passed"
        noun = "training" if train else "evaluation"
        why = (
            last.reason
            if train and len(gates) == 1
            else f"All {len(gates)} pipeline {noun} step(s) passed."
        )
        return state.gate_verdict(
            "certified", ok, why, certified=True, checks=checks, strict_gate=strict
        )
    blocks = any(g.blocks_export for _, g in gates) or (strict and bool(unclear or (train and gap)))
    if gap and not train and not run.opts.export_anyway:
        blocks = blocks or strict or any(g.strict_gate for _, g in gates)
    verdict = "regressed" if down else "inconclusive"
    status = "blocked" if blocks else "regressed" if down else "indeterminate"
    bits = [
        *(f"{sid}: {g.reason}" for sid, g in unclear),
        *([gap if train else f"{gap}."] if gap else ()),
    ]
    said = "; ".join(bits)
    ruled = {"blocks_export": blocks, "checks": checks, "strict_gate": blocks or strict}
    if base is None:
        msg = said if train else f"Pipeline evaluation {verdict}: {said}"
        return state.gate_verdict(status, verdict, msg, **ruled)
    ruled |= {"blocks_export": blocks or base.blocks_export, "override_reason": ""}
    verdict = "regressed" if base.verdict == "regressed" else verdict
    return replace(
        base,
        status=status,
        verdict=verdict,
        reason=f"{verdict.upper()} — {said}; {base.reason}",
        certified=False,
        **ruled,
    )


def _promote(chosen: state.Artifact | None, run_dir: Path) -> tuple[Path | None, str]:
    kind = chosen.kind if chosen else "bundle"
    source = chosen.path if chosen else None
    if source is None or not source.exists():
        return None, kind
    if source.is_file():
        if kind not in (*flow.QUANT_KINDS, "verdict", "traces"):
            return (None if kind == "harness_patch" else source), kind
        target = run_dir / ("verdict.json" if kind == "verdict" else source.name)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        return target, kind
    own = (
        *_DELIVERY_DIRS,
        *flow.SPECIALIST_BUNDLES,
        "bundle",
        "harness_patch",
        "serving_kit",
        *flow.QUANT_KINDS,
    )
    if kind not in own:
        return source, kind
    target = run_dir / _DELIVERY_DIRS.get(
        kind, f"export-{kind}" if kind in flow.QUANT_KINDS else kind
    )
    if source.resolve() != target.resolve():
        shutil.rmtree(target, ignore_errors=True)
        (copy_tree_resolved_safe if kind == "harness_patch" else shutil.copytree)(source, target)
    if kind == "bundle":
        kind = str(
            (flow.read_json(target / "bundle_manifest.json") or {}).get("artifact_kind") or kind
        )
    return target, kind


def _shown_to(
    readers: str, run: state.Run, doc: Mapping[str, Any], hidden: Mapping[str, set[str]]
) -> dict[str, Any]:
    names = {*hidden, *itertools.chain(*hidden.values())}
    for step in (s for s in run.steps if s.id in hidden):
        names |= {t for t in strings(step.model_dump(mode="json")) if re.search(r"[\\/]", t)}
        names |= {str(step.asked(k)) for k in _SOURCES if step.asked(k)}
    pattern = re.compile(
        rf"(?<!\w)(?:{'|'.join(map(re.escape, names - {run.pipeline.model}))})(?!\w)"
    )

    def named(value: Any) -> bool:
        return isinstance(value, str) and pattern.search(value) is not None

    def shown(value: Any) -> Any:
        if isinstance(value, dict):
            said = {k: None if named(v) else shown(v) for k, v in value.items()}
            if named(value.get("reason")):
                said["reason"] = pattern.sub("a withheld step", value["reason"])
            return said
        if isinstance(value, list):
            texts = (v.values() if isinstance(v, dict) else (v,) for v in value)
            return [shown(v) for v, held in zip(value, texts) if not any(map(named, held))]
        return value

    joint = {"spend", *run.told()}
    left = shown({k: v for k, v in doc.items() if k not in joint} | run.told(*hidden))
    left["withheld_steps"] = len(doc["pipeline_steps"]) - len(left["pipeline_steps"])
    left["withheld_reason"] = (
        f"Steps whose access scope is closed to {readers!r} are left out of this receipt, with the "
        "run's spend. The hygiene report and the verdict files such a step made are not in the bundle either."
    )
    return left


def _attach_receipt(run: state.Run, bundle: Path, receipt: Path, readers: str) -> None:
    doc = flow.read_json(bundle / "bundle_manifest.json")
    if doc is None:
        return
    from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

    kind = doc.get("kind")
    if kind == "cartridge":
        verify_cartridge_bundle(bundle)
    shutil.copyfile(receipt, bundle / "receipt.json")
    hidden = run.hidden_from(readers)
    if hidden:
        flow.write_json(
            bundle / "receipt.json", _shown_to(readers, run, flow.read_json(receipt) or {}, hidden)
        )
    listed = list((doc.get("files") or {}).values())
    bare = kind in flow.HEADS or (listed and all(isinstance(v, str) for v in listed))
    seal_tree(
        bundle,
        {**doc, **({"receipt_file": "receipt.json"} if bare else {}), "has_receipt": True},
        sizes=not bare,
    )
    if kind == "cartridge":
        verify_cartridge_bundle(bundle)


def _export_record(
    run: state.Run, step: StepSpec, delivered: Path | None, kind: str, gate: GateVerdict
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "performed": delivered is not None,
        "blocked": gate.blocks_export,
        "path": delivered and str(delivered),
        "mode": kind,
        "delivery_step": step.id,
    }
    if delivered is None or (delivered / "bundle_manifest.json").is_file():
        return record
    found = inspect_artifact(delivered, format_name=kind)
    shape = kind if kind in _DELIVERY_DIRS else state.kind_on_disk(delivered, kind)
    root = run.dir.resolve()
    here = delivered.resolve()
    name = here.relative_to(root).as_posix() if here.is_relative_to(root) else delivered.name
    record |= {
        "artifact_digest": found.digest,
        "digest": found.digest,
        "files": list(found.files),
        "retained_artifacts": {name: kept_record(delivered, shape, found.digest)},
    }
    if shape in _DELIVERY_DIRS:
        record |= {f"{shape}_path": str(delivered), f"{shape}_digest": found.digest}
    return record


def _evidence(run: state.Run, delivered: Path | None, verdict: Mapping[str, Any]) -> list[Any]:
    data: list[Any] = []
    judged: list[Any] = []
    for res in run.results:
        made = (res.artifact_path, res.receipt_path)
        if res.kind in _DATA_KINDS:
            data.extend(made)
        judged.extend((*made, *(res.metrics.get("measurement_files") or {}).values()))
    if delivered is not None:
        judged.extend(
            (delivered, *(p for p in sorted(delivered.rglob("*.json")) if p.name in _BACKING))
        )
    root = run.dir.resolve()
    paths = [Path(f) for f in dict.fromkeys(map(str, filter(None, (*data, *judged))))]
    after = [p for p in paths if p.is_file() and p.resolve().is_relative_to(root)]
    before = [p for p in after if p in data]
    split = {"split_digests": run.split_digests, "test_reads": run.test_reads}
    return state.evidence_bundles(
        (
            ("the untouched model's measurement", run.dir, before or after, split),
            ("the ship-gate verdict", run.dir, after, {**verdict, "test_reads": run.test_reads}),
        )
    )


def _seal(
    run: state.Run, planned: Mapping[str, int], began: float, ledger: Any
) -> flow.PipelineResult:
    loaded = run.pipeline
    aborted = any(r.status in ("failed", "stopped") for r in run.results)
    step, chosen = _delivery(run, aborted)
    verdict, report = _covering(run, chosen)
    gate = _gate(run, chosen, verdict, report)
    given = [a for a in run.made if chosen and a.key in (chosen.holds or (chosen.key,))]
    notes = [gate.reason]
    no_q = all(r.kind != "eval_quantized" for r in run.results)
    if gate.certified and no_q and any(a.kind in flow.QUANT_KINDS for a in given):
        notes.append("It was judged as 16-bit weights, before quantization.")
    unproven = [repr(a.step_id) for a in given if a.unproven]
    if unproven:
        notes.append(
            f"The skill from step {', '.join(unproven)} passed no gate: it was not promoted."
        )
    gate = replace(gate, reason=" ".join(notes))
    held = aborted or gate.blocks_export
    delivered, kind = _promote(None if held else chosen, run.dir)
    kind = chosen.kind if held and chosen else kind
    acl = str((chosen and chosen.acl) or loaded.effective_acl_scope(step))
    labels = {"artifact_kind": kind, "acl_scope": acl}
    done = {r.step_id: r.metrics.get("steps_completed") for r in run.results}
    budget = sum(planned.get(s.id) or int(done.get(s.id) or 0) for s in run.steps)
    read = [str(s.asked(k) or "") for s in run.steps for k in _SOURCES]
    played = [n for n in read if n.startswith(("harbor:", "vf:", "env:"))]
    tx = SimpleNamespace(
        kind=f"pipeline:{step.kind}",
        backend="pipeline",
        dataset=next((n for n in read if n and n not in played), None),
        environment=next(iter(played), None),
    )
    described = SimpleNamespace(
        run=loaded.run,
        model=loaded.model or "-",
        transform=tx,
        budget=SimpleNamespace(steps=budget),
        source=loaded.source,
    )
    elapsed = round(time.perf_counter() - began, 3)
    sections = {
        **run.told(),
        "coopt_report": report.to_dict() if report is not None else None,
        "pipeline_context": run.provenance(),
        "spend": ledger.snapshot() if ledger is not None else None,
    }
    traded = {
        "budget_steps": budget,
        "wall_clock_seconds": elapsed,
        "wall_seconds": elapsed,
        **labels,
    }
    ev = _evidence(run, delivered, {"status": gate.status, "verdict": gate.verdict, **labels})
    reasoning = (chosen and chosen.reasoning) or getattr(verdict, "trained_reasoning", None)
    result = state.seal_receipt(
        run.dir,
        gate=gate,
        failed=any(r.status == "failed" for r in run.results),
        artifact=delivered,
        sections=sections,
        traded=traded,
        recipe=described,
        config=loaded.model_dump(mode="json", exclude_none=True),
        outcomes=(),
        stages=run.stages,
        evidence=ev,
        export=_export_record(run, step, delivered, kind, gate),
        pipeline_steps=run.results,
        harness_verdict=verdict,
        split_digests=run.split_digests,
        test_reads=run.test_reads,
        trained_reasoning=reasoning,
        **labels,
    )
    if delivered is not None:
        _attach_receipt(run, delivered, result.receipt_path, acl)
    return result
