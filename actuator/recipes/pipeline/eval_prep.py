"""Held-out splitting, pre-flight environment/example checks, downloads, and strict reference measurement."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, ActuatorRefusal, plain_error, refusal_record
from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import HeldoutScore
from actuator.eval.spec import LM_EVAL, REFUSALS, is_pack, lm_eval_task
from actuator.probes import ProbePack, load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.pipeline._eval_prep_heldout import (
    UNPLANNED as UNPLANNED,
    HeldOut as HeldOut,
    _builtin_env_is_splittable as _builtin_env_is_splittable,
    _effective_reward,
    _outside_judges as _outside_judges,
    asked_check,
    check_summary as check_summary,
    outside_calls as outside_calls,
    plan_held_out as plan_held_out,
    write_held_out as write_held_out,
)
from actuator.recipes.pipeline._eval_prep_preflight import (
    PRE_FLIGHT_FILE as PRE_FLIGHT_FILE,
    PRE_FLIGHT_SCHEMA as PRE_FLIGHT_SCHEMA,
    SPLIT_ENV as SPLIT_ENV,
    UNFILTERED_TRAIN as UNFILTERED_TRAIN,
    _with_handed_split as _with_handed_split,
    check_environment as check_environment,
    pre_flight as pre_flight,
    pre_flight_env_spec as pre_flight_env_spec,
    pre_flight_notes as pre_flight_notes,
    with_split as with_split,
)
from actuator.recipes.pipeline.types import (
    _CLAIMED,
    _DISTRIBUTED_ENVIRONMENT,
    _DISTRIBUTED_PREFIXES,
    _PREPARED,
    DECODE_LENGTH,
    PHASES_FILE,
    ChildFailed,
    FlowError,
    Reference,
    StageRecord,
    _engine,
    _phase,
    _write_whole,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source, resolve_distill_teacher

logger = logging.getLogger(__name__)


def _framed_heldout_plan(recipe: ApplianceRecipe) -> dict[str, Any] | None:
    planned = heldout_check.plan(recipe)
    if (
        planned is not None
        and getattr(recipe, "judge", None)
        and planned.get("shape") != "text"
        and planned.get("metric") != heldout_check.PAIRWISE
    ):
        ev = getattr(recipe, "eval", None)
        if ev is None or getattr(ev, "generation_samples", None) is None:
            planned = {**planned, "examples": len(planned.get("rows") or ())}
    return planned


def _scorers(recipe: ApplianceRecipe, packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    probes = dict.fromkeys(recipe.probes)
    planned = (
        _framed_heldout_plan(recipe)
        if (recipe.transform.dataset is not None and recipe.eval_mode != "none")
        else None
    )
    if planned is None and recipe.transform.dataset is not None and asked_check(recipe):
        raise FlowError(
            (
                f"{recipe.transform.dataset}: the split this run started with is no longer "
                "intact, so there are no held-out rows to judge on."
            )
        )
    return {
        "packs": list(packs),
        "heldout": planned,
        "lm_eval": [t for t in map(lm_eval_task, probes) if t is not None],
    }


def _packs_only(packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    return {"packs": list(packs), "heldout": None, "lm_eval": []}


def _measurement_batch(recipe: ApplianceRecipe) -> int:
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    return recipe.evaluation.batch if recipe.evaluation is not None else DEFAULT_BATCH_SIZE


def _keyed_plan(planned: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    rows = (planned or {}).get("rows") or ()
    if not any(isinstance(r, Mapping) and r.get("images") for r in rows):
        return planned
    return {
        **planned,
        "rows": [
            {**r, "images": [Path(str(f)).name for f in r["images"]]}
            if (isinstance(r, Mapping) and r.get("images"))
            else r
            for r in rows
        ],
    }


def _cache_key(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any] | None = None,
) -> str:
    def _ver(pkg: str) -> str | None:
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    scorers = scorers or _packs_only(packs)
    payload = json.dumps(
        {
            "model": _declared_source(recipe, "model"),
            "libraries": {n: _ver(n) for n in ("torch", "transformers")},
            "original_sources": {
                r: rec["identity"] for r, rec in sorted(_reference_source_records(recipe).items())
            },
            "seed": recipe.run.seed,
            "max_new_tokens": DECODE_LENGTH,
            "generation": "measure, batched, 13",
            "batch_size": _measurement_batch(recipe),
            "tokenizer": _declared_source(recipe, "tokenizer"),
            **(
                {"chat_template": _declared_source(recipe, "chat_template")}
                if recipe.trainer_settings.chat_template
                else {}
            ),
            **({"model_args": dict(recipe.model_args)} if recipe.model_args else {}),
            "evaluation": None if recipe.evaluation is None else asdict(recipe.evaluation),
            "numerics": list(_scoring_numerics(recipe)),
            "packs": {n: p.digest() for n, p in sorted(packs.items())},
            "heldout": _keyed_plan(scorers["heldout"]),
            "lm_eval": {
                "tasks": scorers["lm_eval"],
                "version": _ver("lm_eval") if scorers["lm_eval"] else None,
            },
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _kept_measurements() -> Path:
    from actuator.recipes.hardware import home

    return home() / "measurements"


def _measurement_digest(measured: Mapping[str, Any]) -> str:
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                {k: measured[k] for k in ("completions", "heldout", "lm_eval")}, sort_keys=True
            ).encode()
        ).hexdigest()
    )


def _kept_measurement(
    data: bytes, key: str, model: str, sources: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(data)
    try:
        measured = {
            "completions": {n: list(t) for n, t in raw["completions"].items()},
            "heldout": raw.get("heldout"),
            "lm_eval": dict(raw.get("lm_eval") or {}),
        }
        fields = {
            "device": str(raw["device"]),
            "dtype": str(raw["dtype"]),
            "placement": raw.get("placement"),
            "batch": int(raw["batch"]),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete measurement record: {type(exc).__name__} {exc}") from None
    if str(raw.get("digest", "")) != _measurement_digest(measured):
        raise ValueError("digest mismatch")
    if raw.get("key") != key or raw.get("model") != model or raw.get("original_sources") != sources:
        raise ValueError("records another key, model, or source")
    return measured, fields


def baseline(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path,
    *,
    use_cache: bool = True,
    scorers: Mapping[str, Any] | None = None,
    log: Path | None = None,
) -> Reference:
    recipe = _bind_original_sources(recipe)
    scorers = scorers or _packs_only(packs)
    key = _cache_key(recipe, packs, scorers)
    sources = _reference_source_records(recipe)
    model = _declared_source(recipe, "model")
    own = Path(run_dir) / f"reference-{key}.json"
    kept = _kept_measurements() / f"reference-{key}.json"
    passed = []
    for path in (own, kept) if use_cache else ():
        try:
            if not path.is_file():
                continue
            data = path.read_bytes()
            measured, fields = _kept_measurement(data, key, model, sources)
        except (OSError, ValueError) as exc:
            passed.append(f"cached measurement at {path} skipped ({exc})")
            logger.warning("%s", passed[-1])
            continue
        if path == kept:
            _write_whole(own, data)
        return _reference(
            recipe,
            packs,
            scorers,
            measured,
            cached=True,
            key=key,
            note=f"read from cached measurement at {kept}" if path == kept else "",
            **fields,
        )
    measured = _measure_untouched(recipe, scorers, log)
    device, dtype = measured["numerics"]
    payload = json.dumps(
        {
            "key": key,
            "model": model,
            "original_sources": sources,
            "device": device,
            "dtype": dtype,
            "placement": measured.get("placement"),
            "batch": measured["batch"],
            "digest": _measurement_digest(measured),
            "completions": measured["completions"],
            "heldout": measured["heldout"],
            "lm_eval": measured["lm_eval"],
        },
        indent=1,
    ).encode()
    _write_whole(own, payload)
    held = measured["heldout"] or {}
    if not (
        held.get("metric") == heldout_check.TASK_REWARD
        and any(v is None for v in held.get("values") or ())
    ):
        try:
            _write_whole(kept, payload)
        except OSError as exc:
            logger.warning("could not cache reference measurement at %s (%s)", kept, exc)
    return _reference(
        recipe,
        packs,
        scorers,
        measured,
        cached=False,
        key=key,
        device=device,
        dtype=dtype,
        placement=measured.get("placement"),
        batch=measured["batch"],
        note=f"measured again: {'; '.join(passed)}" if passed else "",
    )


def _models(recipe: ApplianceRecipe) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [("model", recipe.model)]
    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    if teacher and teacher != recipe.model:
        out.append(("teacher", teacher))
    for tid, spec in sorted((recipe.transform.teacher_models or {}).items()):
        if spec and spec != recipe.model:
            out.append((f"teacher:{tid}", spec))
    return out


def _weights(recipe: ApplianceRecipe, *, role: str = "model") -> tuple[str, ...]:
    from actuator.adapters.trl.methods import HF_WEIGHTS

    if role == "model" and getattr(recipe, "gguf_file", None):
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        return expand_gguf_shard_patterns(str(recipe.gguf_file))
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS

        return MLX_WEIGHTS
    return HF_WEIGHTS


def download(
    recipe: ApplianceRecipe, *, on_bytes: Callable[[str, int, int], None] | None = None
) -> None:
    from actuator.adapters.trl.methods import pinned_snapshot

    for role, model in _models(recipe):
        try:
            pinned_snapshot(
                model,
                _weights(recipe, role=role),
                on_bytes=None if on_bytes is None else functools.partial(on_bytes, role),
            )
        except ActuatorRefusal:
            raise
        except Exception as exc:
            msg = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
            sentence = plain_error(exc, subject=f"the {role} {model}")
            if sentence is None:
                raise FlowError(
                    (
                        f"Could not download {model}: {msg}. Check the network and free disk, "
                        "then try again."
                    )
                ) from exc
            rec = refusal_record(exc)
            raise FlowError(
                sentence,
                code=rec["code"],
                facts={**rec["facts"], role: model},
                remedies=rec["remedies"],
            ) from exc


def download_phase(recipe: ApplianceRecipe, run_dir: Path | None) -> None:
    from actuator.adapters.trl.methods import abort_fetch, snapshot_bytes
    from actuator.cli.launch import first_on_sigterm

    fetched: dict[str, tuple[int, int]] = {}
    total: int | None = None
    if run_dir is not None:
        seen = {m: _weights(recipe, role=r) for r, m in _models(recipe)}
        sizes = [snapshot_bytes(m, pat) for m, pat in seen.items()]
        total = None if None in sizes else sum(s or 0 for s in sizes)
    _phase(run_dir, "download", "started", (0, total or 0))
    lock = threading.Lock()
    last = [time.monotonic()]

    def _on_bytes(role: str, done: int, bars_total: int) -> None:
        with lock:
            fetched[role] = (done, bars_total)
            if time.monotonic() - last[0] >= 1:
                last[0] = time.monotonic()
                done_s = sum(d for d, _ in fetched.values())
                _phase(
                    run_dir,
                    "download",
                    "started",
                    (min(done_s, total), total)
                    if total is not None
                    else (done_s, sum(t for _, t in fetched.values())),
                )

    with first_on_sigterm(abort_fetch):
        download(recipe, on_bytes=None if run_dir is None else _on_bytes)
    done_s = sum(d for d, _ in fetched.values())
    _phase(
        run_dir,
        "download",
        "done",
        (total, total) if total is not None else (done_s, sum(t for _, t in fetched.values())),
    )


def _bind_original_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    if recipe.original_sources:
        return recipe
    from actuator.adapters.trl.methods import HF_WEIGHTS, source_binding

    m_weights: Sequence[str] = _weights(recipe, role="model")
    t_weights: Sequence[str] = HF_WEIGHTS if _engine(recipe) != "mlx" else m_weights
    model_b = source_binding(recipe.model, m_weights)
    by_loc = {recipe.model: model_b}

    def _bind(spec: str, sw: Sequence[str] = ()) -> dict[str, str]:
        found = by_loc.setdefault(spec, source_binding(spec, sw))
        return {**found, "declared": spec}

    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    sources = {
        "model": model_b,
        "tokenizer": _bind(recipe.tokenizer or recipe.model),
        **(
            {"chat_template": _bind(recipe.trainer_settings.chat_template)}
            if recipe.trainer_settings.chat_template
            else {}
        ),
        **({"teacher": _bind(teacher, t_weights)} if teacher else {}),
        **{
            f"teacher:{tid}": _bind(spec, t_weights)
            for tid, spec in sorted((recipe.transform.teacher_models or {}).items())
        },
    }
    return recipe.bind_original_sources(sources)


def _bind_handed_off_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    from actuator.recipes.pipeline.types import ORIGINAL_SOURCES_ENV

    raw = os.environ.get(ORIGINAL_SOURCES_ENV)
    if raw is None:
        return recipe
    try:
        sources = json.loads(raw)
        if not isinstance(sources, Mapping):
            raise TypeError("source binding record is not a mapping")
        return recipe.bind_original_sources(sources) if sources else recipe
    except (TypeError, ValueError) as exc:
        raise FlowError(
            (
                f"Invalid source-binding record ({exc}); cannot verify prepared sources. "
                "Nothing was trained."
            )
        ) from exc


def _source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    if not recipe.original_sources:
        recipe = _bind_original_sources(recipe)
    return {role: dict(rec) for role, rec in recipe.original_sources.items()}


def _reference_source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    sources = _source_records(recipe)
    return {
        role: sources[role] for role in ("model", "tokenizer", "chat_template") if role in sources
    }


def _declared_source(recipe: ApplianceRecipe, role: str) -> str:
    rec = recipe.original_sources.get(role)
    if rec is not None:
        return str(rec["declared"])
    return (
        recipe.tokenizer or recipe.model
        if role == "tokenizer"
        else (
            str(recipe.trainer_settings.chat_template) if role == "chat_template" else recipe.model
        )
    )


def measure_reference(
    recipe: ApplianceRecipe,
    out_dir: Path,
    *,
    use_cache: bool = True,
    verbose: bool = False,
    log: Path | None = None,
) -> ApplianceRecipe:
    run_dir = _CLAIMED.pop() if _CLAIMED else None
    root = Path(out_dir).resolve()
    if run_dir is not None and root not in (run_dir.resolve(), run_dir.resolve().parent):
        run_dir = None
    if run_dir is not None:
        (run_dir / PHASES_FILE).write_text("", encoding="utf-8")
    t0 = time.perf_counter()
    download_phase(recipe, run_dir)
    recipe = _bind_original_sources(recipe)
    detail = ", ".join(
        f"{m} (local folder)" if Path(hub_source(m)[0]).expanduser().exists() else f"{m} in cache"
        for _, m in _models(recipe)
    )
    stages = [StageRecord("download", "completed", time.perf_counter() - t0, detail)]
    if verbose:
        print(f"download: {detail}")
    packs = {n: load_pack(n) for n in dict.fromkeys(recipe.probes) if is_pack(n)}
    t1 = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    ref = baseline(
        recipe, packs, Path(out_dir), use_cache=use_cache, scorers=_scorers(recipe, packs), log=log
    )
    _phase(run_dir, "measure_original", "done")
    bdetail = f"key {ref.key} ({ref.device} / {ref.dtype}){f'; {ref.note}' if ref.note else ''}"
    stages.append(
        StageRecord(
            "baseline", "cached" if ref.cached else "measured", time.perf_counter() - t1, bdetail
        )
    )
    if verbose:
        print(f"baseline: {bdetail}")
    _PREPARED[:] = stages
    return recipe


def reference_was_cached() -> bool:
    return bool(_PREPARED) and _PREPARED[-1].name == "baseline" and _PREPARED[-1].status == "cached"


def _reference(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: dict[str, Any],
    **fields: Any,
) -> Reference:
    scores, heldout = _scored(_effective_reward(recipe), packs, scorers, measured)
    if heldout is not None:
        broken = sum(1 for v in heldout.values if v is not None and not math.isfinite(v))
        if broken:
            raise FlowError(
                (
                    f"The original model produced non-finite scores on {broken} of {heldout.n} "
                    f"held-out rows ({fields['device']} / {fields['dtype']}). Try training.dtype: "
                    "bfloat16 or float32. Nothing was trained."
                )
            )
    return Reference(
        scores=scores,
        completions=measured["completions"],
        heldout=heldout,
        measured=measured,
        **fields,
    )


def _scored(
    reward: str | None,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: Mapping[str, Any],
) -> tuple[dict[str, PackScore], HeldoutScore | None]:
    scores = {n: packs[n].score(list(measured["completions"][n])) for n in packs}
    for task, found in measured.get("lm_eval", {}).items():
        items = found["items"]
        if items is None:
            raise FlowError(
                (
                    f"{LM_EVAL}{task} scores continuously rather than pass/fail per item; use "
                    "a binary-scored task, heldout, or a probe pack."
                )
            )
        scores[LM_EVAL + task] = PackScore(
            pack=LM_EVAL + task,
            n=len(items),
            scored=len(items),
            hits=int(sum(items)),
            per_probe=tuple(items),
            digest=found["digest"],
        )
    raw = measured.get("heldout")
    if raw is None:
        return scores, None
    values = raw.get("values")
    passes = {}
    rl_int = None
    if raw["metric"] == "reward":
        from actuator.adapters.trl.measure import grade, grade_rl_integrity

        plan = scorers["heldout"]
        samples = int(raw.get("samples") or 1)
        flat = grade(
            str(reward), {**plan, "rows": [r for r in plan["rows"] for _ in range(samples)]}, raw
        )
        groups = [flat[i : i + samples] for i in range(0, len(flat), samples)]
        values = [sum(g) / samples for g in groups]
        passes = heldout_check.pass_at_k(groups)
        if isinstance(reward, str) and reward.strip():
            rl_int = grade_rl_integrity(reward, plan, raw)
    return scores, HeldoutScore(
        metric=raw["metric"],
        values=tuple(values),
        answers=tuple(raw.get("answers") or ()),
        passes=passes,
        answers_eos=tuple(bool(x) for x in (raw.get("answers_eos") or ())),
        rl_integrity=rl_int,
        completions=tuple(str(t) for t in raw.get("completions") or ())
        if raw["metric"] == "reward"
        else (),
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
    )


def _refusals_block(
    original: Mapping[str, PackScore], trained: Mapping[str, PackScore]
) -> dict[str, Any] | None:
    if REFUSALS not in trained:
        return None
    return {
        "original": original[REFUSALS].fraction,
        "trained": trained[REFUSALS].fraction,
        "n": trained[REFUSALS].n,
    }


def _measure_untouched(
    recipe: ApplianceRecipe, scorers: Mapping[str, Any], log: Path | None = None
) -> dict[str, Any]:
    from actuator.adapters.trl.appliance import template_source

    return _measure(
        recipe,
        scorers,
        model=recipe.model,
        tokenizer=recipe.tokenizer,
        numerics=_scoring_numerics(recipe),
        what="the original model",
        log=log,
        chat_template=template_source(recipe),
    )


def _final_measurement(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    model_dir: Path,
    numerics: tuple[str, str | None],
    batch: int | None = None,
    log: Path | None = None,
    digest: bool = False,
) -> dict[str, Any]:
    kl = [n for n in scorers["packs"] if load_pack(n).harmless]
    return _measure(
        recipe,
        scorers,
        model=str(model_dir),
        tokenizer=None,
        numerics=numerics,
        what="the trained model",
        log=log,
        **({"kl": {"against": recipe.model, "packs": kl}} if kl else {}),
        **({"batch": batch} if batch is not None else {}),
        **({"digest": True} if digest else {}),
    )


def _measure(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    *,
    model: str,
    tokenizer: str | None,
    numerics: tuple[str, str | None],
    what: str,
    log: Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    device, dtype = numerics
    spec = {
        "model": model,
        "tokenizer": tokenizer,
        "seed": recipe.run.seed,
        "device": device,
        "dtype": dtype,
        "profile": None if recipe.evaluation is None else asdict(recipe.evaluation),
        "model_args": dict(recipe.model_args),
        **scorers,
        **extra,
    }
    return run_measurement(spec, what, log=log)


def run_measurement(
    spec: Mapping[str, Any], what: str, *, doing: str = "Measuring", log: Path | None = None
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="actuator-measure-") as work:
        out = Path(work) / "measured.json"
        spec_file = Path(work) / "spec.json"
        spec_file.write_text(json.dumps({**spec, "out": str(out)}), encoding="utf-8")
        from actuator.cli import launch

        plays = (spec.get("heldout") or {}).get("metric") == heldout_check.TASK_REWARD
        env = {
            **{
                k: v
                for k, v in os.environ.items()
                if k not in _DISTRIBUTED_ENVIRONMENT and not k.startswith(_DISTRIBUTED_PREFIXES)
            },
            **(launch.playing() if plays else {}),
        }
        started = time.perf_counter()
        if log is not None:
            sys.stdout.flush()
            sys.stderr.flush()
        with (
            log.open("ab") if log is not None else contextlib.nullcontext() as output,
            subprocess.Popen(
                [sys.executable, "-m", "actuator.adapters.trl.measure", str(spec_file)],
                stdout=subprocess.PIPE if output is None else output,
                stderr=subprocess.PIPE if output is None else subprocess.STDOUT,
                text=output is None,
                env=env,
            ) as proc,
        ):
            try:
                stdout, stderr = proc.communicate()
            finally:
                try:
                    launch._stop(proc, timeout=60)
                finally:
                    if plays:
                        launch.after_playing()
        result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        if "refused" in result:
            rec = result.get("refusal") or {}
            raise FlowError(
                f"{doing} {what}: {result['refused']}",
                code=rec.get("code"),
                facts=rec.get("facts"),
                remedies=rec.get("remedies", ()),
            )
        if proc.returncode != 0 and log is not None:
            raise ChildFailed(f"{doing.lower()} {what}", proc.returncode, log)
        if proc.returncode != 0:
            raise ActuatorDefect(
                (
                    f"{doing} {what}: subprocess exited {proc.returncode}\nstdout:\n{stdout}"
                    f"\nstderr:\n{stderr}"
                )
            )
        return {**result, "seconds": time.perf_counter() - started}


def _scoring_numerics(
    recipe: ApplianceRecipe, reference: Reference | None = None
) -> tuple[str, str | None]:
    prof = recipe.evaluation
    if prof is not None and not prof.batch_only:
        return prof.device, prof.dtype
    if reference is not None:
        return reference.device, reference.dtype
    from actuator.adapters.trl.appliance import appliance_device, appliance_dtype

    dev = appliance_device(recipe)
    dt = appliance_dtype(recipe)
    return dev, ("float32" if dt is None and dev == "mps" else dt)
