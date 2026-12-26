"""The models a run loads, and scoring one of them in a process of its own."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from actuator.adapters.mlx import MLX_WEIGHTS
from actuator.adapters.trl import methods
from actuator.compress._gguf_contracts import expand_gguf_shard_patterns
from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import HeldoutScore, heldout_score
from actuator.eval.spec import LM_EVAL, REFUSALS, is_pack, lm_eval_task, vllm_spec
from actuator.io.atomic import atomic_write_bytes
from actuator.probes import ProbePack, load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.hardware import home
from actuator.recipes.pipeline import types as flow
from actuator.recipes.pipeline.heldout import asked_check, comparing_judge, effective_reward
from actuator.recipes.schema import ApplianceRecipe, Measurement, hub_source
from actuator.runtime._process import ask_module, first_on_sigterm

DECODE_LENGTH = 24
_PREPARED: list[flow.StageRecord] = []


def models_of(recipe: ApplianceRecipe) -> dict[str, str]:
    """Every model whose weights the run loads, by the role it plays."""
    others = {
        r: n for r, n in recipe.models().items() if r.startswith("teacher") and n != recipe.model
    }
    return {"model": recipe.model, **others}


def weight_files(recipe: ApplianceRecipe, role: str) -> tuple[str, ...]:
    if role == "model" and recipe.gguf_file:
        return expand_gguf_shard_patterns(str(recipe.gguf_file))
    return MLX_WEIGHTS if recipe.trainer_settings.engine == "mlx" else methods.HF_WEIGHTS


def download_phase(recipe: ApplianceRecipe, run_dir: Path | None) -> None:
    """Fetch every model the run loads, recording the bytes as they arrive."""
    wanted = {role: (name, weight_files(recipe, role)) for role, name in models_of(recipe).items()}
    total = sum(methods.snapshot_bytes(*src) or 0 for src in wanted.values()) if run_dir else 0
    fetched: dict[str, int] = {}
    said_at = time.monotonic()

    def say(state: str) -> None:
        done = sum(fetched.values())
        flow.emit_progress(run_dir, "download", state, (done, max(done, total)))

    def on_bytes(role: str, done: int, _size: int) -> None:
        nonlocal said_at
        fetched[role] = done
        if time.monotonic() - said_at >= 1:
            said_at = time.monotonic()
            say("started")

    say("started")
    with first_on_sigterm(methods.abort_fetch):
        for role, (model, files) in wanted.items():
            watch = functools.partial(on_bytes, role) if run_dir else None
            try:
                methods.pinned_snapshot(model, files, on_bytes=watch)
            except ActuatorRefusal:
                raise
            except Exception as exc:
                sentence = plain_error(exc, subject=f"the {role} {model}")
                said = refusal_record(exc) if sentence else {}
                raise flow.FlowError(
                    sentence or f"Could not download {model}: {exc}",
                    code=said.get("code"),
                    facts={**said.get("facts", {}), role: model},
                    remedies=said.get("remedies", ()),
                ) from exc
    fetched = {"all": max(total, sum(fetched.values()))}
    say("done")


def with_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """The recipe pinned to the exact commit or digest of everything it loads."""
    if recipe.original_sources:
        return recipe
    named = recipe.models()
    bound: dict[str, dict[str, Any]] = {}
    for role, spec in named.items():
        if spec not in bound:
            weights = role == "model" or role.startswith("teacher")
            bound[spec] = methods.source_binding(
                spec, weight_files(recipe, role) if weights else ()
            )
    return recipe.bind_original_sources({role: bound[spec] for role, spec in named.items()})


def with_handed_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """In a launched training process: the sources its launcher pinned."""
    sources = json.loads(os.environ.get(flow.ORIGINAL_SOURCES_ENV) or "{}")
    return recipe.bind_original_sources(sources) if sources else recipe


def run_measurement(
    spec: Mapping[str, Any], what: str, *, doing: str = "Measuring", log: Path | None = None
) -> dict[str, Any]:
    from actuator.runtime import launch

    began = time.perf_counter()
    held = spec.get("heldout") or {}
    vllm_url = str(spec.get("vllm_url") or "").strip()
    pure_reward = isinstance(held, Mapping) and held.get("metric") == "reward"
    if (
        vllm_url
        and pure_reward
        and not (spec.get("packs") or spec.get("lm_eval") or spec.get("kl"))
    ):
        raw = heldout_check.generate_heldout_via_vllm(
            held, vllm_url, served_model=spec.get("served_model"), label=f"{doing} {what} (vLLM)"
        )
        return {
            "numerics": [str(spec.get("device") or "cuda"), str(spec.get("dtype") or "bfloat16")],
            "batch": int((spec.get("profile") or {}).get("batch_size") or 16),
            "completions": {},
            "heldout": raw,
            "lm_eval": {},
            "seconds": time.perf_counter() - began,
        }
    plays = held.get("metric") == heldout_check.TASK_REWARD
    n_rows = len(held.get("rows") or ())
    if n_rows >= 25:
        print(f"  {doing} {what} ({n_rows} held-out rows)...", file=sys.stderr, flush=True)
    env = launch.playing() if plays else None
    try:
        found = ask_module(
            "actuator.adapters.trl.measure", spec, doing=f"{doing} {what}", env=env, log=log
        )
    finally:
        if plays:
            launch.after_playing()
    elapsed = time.perf_counter() - began
    if n_rows >= 25:
        print(f"  Finished {doing.lower()} {what} in {elapsed:.1f}s.", file=sys.stderr, flush=True)
    return {**found, "seconds": elapsed}


def measure(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    what: str,
    *,
    model: str,
    numerics: tuple[str, str | None],
    log: Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    vllm_url = extra.get("vllm_url")
    if vllm_url is None and model == recipe.model:
        candidate = (recipe.trainer_args or {}).get("vllm_server_base_url") or os.environ.get(
            "ACTUATOR_VLLM_SERVER"
        )
        if candidate:
            from actuator.eval.providers import parse_provider_spec, served_context

            base = parse_provider_spec(vllm_spec(str(candidate))).base_url
            if served_context(base, "", "", True) is not None:
                vllm_url = base
    spec = {
        "model": model,
        "tokenizer": None,
        "seed": recipe.run.seed,
        "device": numerics[0],
        "dtype": numerics[1],
        "profile": _measurement(recipe),
        "model_args": dict(recipe.model_args),
        **({"vllm_url": vllm_url} if vllm_url else {}),
        **scorers,
        **extra,
    }
    return run_measurement(spec, what, log=log)


def _measurement(recipe: ApplianceRecipe) -> dict[str, Any] | None:
    return (
        recipe.eval.model_dump(include=set(Measurement.model_fields), exclude_defaults=True) or None
    )


def _scoring_numerics(
    recipe: ApplianceRecipe, reference: flow.Reference | None = None
) -> tuple[str, str | None]:
    if recipe.eval.whole:
        return recipe.eval.device, recipe.eval.dtype
    if reference is not None:
        return reference.device, reference.dtype
    from actuator.adapters.trl.appliance import appliance_device, appliance_dtype

    device = appliance_device(recipe)
    dtype = appliance_dtype(recipe)
    return device, "float32" if dtype is None and device == "mps" else dtype


def probe_packs(recipe: ApplianceRecipe) -> dict[str, ProbePack]:
    return {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}


def heldout_plan(recipe: ApplianceRecipe) -> dict[str, Any] | None:
    plan = heldout_check.plan(recipe)
    if plan is None or not comparing_judge(recipe):
        return plan
    whole = plan.get("shape") != "text" and plan.get("metric") != heldout_check.PAIRWISE
    return (
        {**plan, "examples": len(plan.get("rows") or ())}
        if whole and recipe.eval.generation_samples is None
        else plan
    )


def scorers_for(recipe: ApplianceRecipe, packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    dataset = recipe.transform.dataset
    plan = heldout_plan(recipe) if dataset is not None and recipe.eval.mode != "none" else None
    if plan is None and dataset is not None and asked_check(recipe):
        raise flow.FlowError(f"{dataset}: split missing held-out rows.")
    tasks = list(filter(None, map(lm_eval_task, dict.fromkeys(recipe.probes))))
    return {"packs": list(packs), "heldout": plan, "lm_eval": tasks}


def _scored(
    reward: str | None,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: Mapping[str, Any],
) -> tuple[dict[str, PackScore], HeldoutScore | None]:
    scores = {name: pack.score(list(measured["completions"][name])) for name, pack in packs.items()}
    for task, found in (measured.get("lm_eval") or {}).items():
        items = found["items"]
        if items is None:
            raise flow.FlowError(f"{LM_EVAL}{task} does not score each item as passed or failed.")
        name = LM_EVAL + task
        scores[name] = PackScore(
            pack=name,
            n=len(items),
            scored=len(items),
            hits=int(sum(items)),
            per_probe=tuple(items),
            digest=found["digest"],
        )
    raw = measured.get("heldout")
    return scores, raw and heldout_score(scorers.get("heldout"), reward, raw)


def _refusals_block(
    original: Mapping[str, PackScore], trained: Mapping[str, PackScore]
) -> dict[str, Any] | None:
    if REFUSALS not in trained:
        return None
    after = trained[REFUSALS]
    return {"original": original[REFUSALS].fraction, "trained": after.fraction, "n": after.n}


def _digest_of(measured: Mapping[str, Any]) -> str:
    kept = {k: measured[k] for k in ("completions", "heldout", "lm_eval")}
    return f"sha256:{hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()}"


def _installed(package: str) -> str | None:
    with contextlib.suppress(PackageNotFoundError):
        return version(package)
    return None


def _reference_key(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    sources: Mapping[str, Mapping[str, Any]],
) -> str:
    plan = scorers["heldout"]
    if plan is not None:
        plan = {
            **plan,
            "rows": [
                {**r, "images": [Path(str(img)).name for img in r["images"]]}
                if isinstance(r, Mapping) and r.get("images")
                else r
                for r in plan.get("rows") or ()
            ],
        }
    tasks = scorers["lm_eval"]
    doc = {
        "model": sources["model"]["declared"],
        "libraries": {name: _installed(name) for name in ("torch", "transformers")},
        "original_sources": {role: bound["identity"] for role, bound in sorted(sources.items())},
        "seed": recipe.run.seed,
        "max_new_tokens": DECODE_LENGTH,
        "generation": "measure, batched, 13",
        "batch_size": recipe.eval.batch,
        "tokenizer": sources["tokenizer"]["declared"],
        "evaluation": _measurement(recipe),
        "numerics": list(_scoring_numerics(recipe)),
        "packs": {name: pack.digest() for name, pack in sorted(packs.items())},
        "heldout": plan,
        "lm_eval": {"tasks": tasks, "version": _installed("lm_eval") if tasks else None},
        **(
            {"chat_template": sources["chat_template"]["declared"]}
            if recipe.trainer_settings.chat_template
            else {}
        ),
        **({"model_args": dict(recipe.model_args)} if recipe.model_args else {}),
    }
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


def original_scores(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    folder: Path,
    *,
    use_cache: bool = True,
    log: Path | None = None,
) -> flow.Reference:
    """The original model's scores: this run's, an earlier run's of the same setup, or new ones."""
    from actuator.adapters.trl.appliance import template_source

    recipe = with_sources(recipe)
    bound = recipe.original_sources
    sources = {
        role: dict(bound[role]) for role in ("model", "tokenizer", "chat_template") if role in bound
    }
    key = _reference_key(recipe, packs, scorers, sources)
    identity = {"key": key, "model": bound["model"]["declared"], "original_sources": sources}
    own = Path(folder) / f"reference-{key}.json"
    kept = home() / "measurements" / own.name

    def intact(doc: Mapping[str, Any] | None) -> bool:
        with contextlib.suppress(KeyError, TypeError):
            return (
                doc is not None
                and all(doc[k] == v for k, v in identity.items())
                and doc["digest"] == _digest_of(doc)
            )
        return False

    found = next((p for p in (own, kept) if use_cache and intact(flow.read_json(p))), None)
    doc = flow.read_json(found) if found else None
    if doc is None:
        measured = measure(
            recipe,
            scorers,
            "the original model",
            model=recipe.model,
            numerics=_scoring_numerics(recipe),
            log=log,
            tokenizer=recipe.tokenizer,
            chat_template=template_source(recipe),
        )
        device, dtype = measured["numerics"]
        doc = {
            **identity,
            "device": device,
            "dtype": dtype,
            "placement": measured.get("placement"),
            "digest": _digest_of(measured),
            **{k: measured[k] for k in ("batch", "completions", "heldout", "lm_eval")},
        }
    if found != own:
        payload = json.dumps(doc, indent=1).encode()
        atomic_write_bytes(own, payload, mode=0o644)
        held = doc["heldout"] or {}
        if found is None and not (
            held.get("metric") == heldout_check.TASK_REWARD and None in held["values"]
        ):
            with contextlib.suppress(OSError):
                atomic_write_bytes(kept, payload, mode=0o644)
    scores, heldout = _scored(effective_reward(recipe), packs, scorers, doc)
    if heldout is not None and any(v is not None and not math.isfinite(v) for v in heldout.values):
        raise flow.FlowError(
            f"The original model scored non-finite values ({doc['device']} / {doc['dtype']})."
        )
    return flow.Reference(
        scores=scores,
        cached=found is not None,
        key=key,
        device=str(doc["device"]),
        dtype=str(doc["dtype"]),
        heldout=heldout,
        batch=int(doc["batch"]),
        measured=doc,
    )


def measure_reference(
    recipe: ApplianceRecipe,
    out_dir: Path,
    *,
    use_cache: bool = True,
    verbose: bool = False,
    log: Path | None = None,
) -> ApplianceRecipe:
    """Download the models and score the original one, before a training stage starts."""
    run_dir = flow._CLAIMED.pop() if flow._CLAIMED else None
    root = Path(out_dir).resolve()
    if run_dir is not None and root not in (run_dir.resolve(), run_dir.resolve().parent):
        run_dir = None
    if run_dir is not None:
        (run_dir / flow.PHASES_FILE).write_text("", encoding="utf-8")
    began = time.perf_counter()
    download_phase(recipe, run_dir)
    recipe = with_sources(recipe)
    said = [
        f"{m} ({'local' if Path(hub_source(m)[0]).expanduser().exists() else 'cache'})"
        for m in models_of(recipe).values()
    ]
    stages = [
        flow.StageRecord("download", "completed", time.perf_counter() - began, ", ".join(said))
    ]
    job = flow.Job(recipe, run_dir, root, stages=stages)
    with job.stage("measure_original", "baseline") as told:
        packs = probe_packs(recipe)
        scorers = scorers_for(recipe, packs)
        found = original_scores(recipe, packs, scorers, Path(out_dir), use_cache=use_cache, log=log)
        told["status"] = "cached" if found.cached else "measured"
        told["detail"] = f"key {found.key} ({found.device}/{found.dtype})"
    if verbose:
        print("\n".join(f"{s.name}: {s.detail}" for s in stages))
    _PREPARED[:] = stages
    return recipe


def reference_was_cached() -> bool:
    return bool(_PREPARED) and _PREPARED[-1].status == "cached"
