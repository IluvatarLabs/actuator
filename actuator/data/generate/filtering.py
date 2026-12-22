"""Difficulty-calibrated GRPO prompt filtering with resumable 2-phase rollout/grade staging."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data._synth import pop_known_options, write_json_safe, write_jsonl_safe
from actuator.data.generate._filtering_cache import (
    _REQUIRED_FILTER_MANIFEST_KEYS as _REQUIRED_FILTER_MANIFEST_KEYS,
    _callable_cache_identity as _callable_cache_identity,
    _check_manifest_match,
    _extract_judge_cache_config as _extract_judge_cache_config,
    _filter_grade_cache_key,
    _filter_row_identities,
    _load_filter_jsonl_cache,
    _normalize_custom_generator_output,
    _resolve_filter_model_and_judge,
    _reward_spec_fingerprint as _reward_spec_fingerprint,
    _split_model_revision as _split_model_revision,
    _validate_filter_manifest_complete,
    _validate_pass_band,
)
from actuator.data.generate.backends import (
    _as_finite_score,
    _combine_scores,
    _grade,
    _grade_env,
    _hf_batched_generate_with_meta,
    _vllm_batched_generate_with_meta,
)
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

FILTER_SCHEMA = "actuator.data-filter/v1"
FILTER_TOKENS = 512
_FILTER_STAGES = frozenset({"all", "generate", "grade"})
_FILTER_OPT_DEFAULTS: dict[str, Any] = {
    "min_pass": None,
    "max_pass": None,
    "pass_threshold": 0.5,
    "enable_thinking": None,
    "reasoning_effort": None,
    "max_new_tokens": None,
    "max_length": None,
    "seed": 0,
    "use_vllm": False,
    "vllm_url": None,
    "batch_size": None,
    "quantization": None,
    "answer_judge": None,
    "judge_reasoning_effort": None,
    "judge_params_b": None,
    "policy_params_b": None,
    "generator": None,
    "scorer": None,
}


def filter_record(out: str | Path) -> Path:
    """Return the companion filter metadata path beside ``out`` (``<out>.filter.json``)."""
    return Path(f"{out}.filter.json")


def _run_rollout_generation(
    prompts: Sequence[Any],
    *,
    model: str,
    samples: int,
    cap_tokens: int,
    opts: Mapping[str, Any],
    on_done: Callable[[int, list[str], list[str | None]], None] | None = None,
) -> tuple[list[list[str]], list[list[str | None]]]:
    seed = int(opts["seed"])
    effort = (
        str(opts["reasoning_effort"]).strip()
        if opts["reasoning_effort"] and str(opts["reasoning_effort"]).strip()
        else None
    )
    if opts["generator"] is not None:
        texts, reasons = _normalize_custom_generator_output(
            opts["generator"](prompts, samples, seed), len(prompts), samples
        )
        if on_done is not None:
            for pos, (tg, rg) in enumerate(zip(texts, reasons, strict=True)):
                on_done(pos, tg, rg)
        return texts, reasons
    if opts["use_vllm"] or opts["vllm_url"]:
        return _vllm_batched_generate_with_meta(
            model,
            prompts,
            samples=samples,
            max_new_tokens=cap_tokens,
            seed=seed,
            vllm_url=opts["vllm_url"],
            enable_thinking=opts["enable_thinking"],
            reasoning_effort=effort,
            batch_size=opts["batch_size"],
            on_prompt_done=on_done,
        )
    return _hf_batched_generate_with_meta(
        model,
        prompts,
        samples=samples,
        max_new_tokens=cap_tokens,
        seed=seed,
        enable_thinking=opts["enable_thinking"],
        reasoning_effort=effort,
        batch_size=opts["batch_size"],
        quantization=opts["quantization"],
        on_prompt_done=on_done,
    )


def _run_rollout_stage(
    prompts: Sequence[Any],
    prompt_ids: Sequence[str],
    prompt_hashes: Sequence[str],
    *,
    work_path: Path | None,
    stage_norm: str,
    existing_manifest: Mapping[str, Any] | None,
    manifest_payload: Mapping[str, Any],
    opts: Mapping[str, Any],
) -> tuple[list[list[str]], list[list[str | None]], int, int]:
    samples = int(manifest_payload["samples"])
    cap_tokens = int(manifest_payload["max_new_tokens"])
    model = str(manifest_payload["model"])
    if work_path is None:
        ans, res = _run_rollout_generation(
            prompts, model=model, samples=samples, cap_tokens=cap_tokens, opts=opts
        )
        return ans, res, 0, len(prompts)

    work_path.mkdir(parents=True, exist_ok=True)
    raw_cache_path = work_path / "raw_rollouts.jsonl"
    raw_cache, needs_repair = _load_filter_jsonl_cache(raw_cache_path)
    if existing_manifest is None and stage_norm in ("all", "generate"):
        write_json_safe(
            work_path / "filter_manifest.json", manifest_payload, indent=2, sort_keys=False
        )

    answers: list[list[str]] = [[] for _ in prompts]
    finish_reasons: list[list[str | None]] = [[] for _ in prompts]
    cached_count = 0
    todo: list[int] = []
    for idx, (pid, phash) in enumerate(zip(prompt_ids, prompt_hashes, strict=True)):
        rec = raw_cache.get(pid)
        rec_s = rec.get("samples") if isinstance(rec, Mapping) else None
        if (
            isinstance(rec, Mapping)
            and rec.get("prompt_sha256") == phash
            and isinstance(rec_s, list)
            and len(rec_s) == samples
        ):
            answers[idx] = [str(s.get("text") or "") for s in rec_s]
            finish_reasons[idx] = [
                str(s["finish_reason"]) if s.get("finish_reason") is not None else None
                for s in rec_s
            ]
            cached_count += 1
        else:
            todo.append(idx)

    if needs_repair and stage_norm in ("all", "generate"):
        write_jsonl_safe(raw_cache_path, list(raw_cache.values()))
    if stage_norm == "grade":
        if todo:
            raise DataRefusal(
                (
                    f"{raw_cache_path}: missing cached rollouts for {len(todo)} of "
                    f"{len(prompts)} prompt(s). Run `actuator data filter --stage generate "
                    f"--work-dir {work_path} ...` first."
                )
            )
        return answers, finish_reasons, cached_count, 0
    if not todo:
        return answers, finish_reasons, cached_count, 0

    with raw_cache_path.open("a", encoding="utf-8") as raw_fh:

        def _append(local_pos: int, texts: list[str], reasons: list[str | None]) -> None:
            oi = todo[local_pos]
            raw_fh.write(
                json.dumps(
                    {
                        "prompt_id": prompt_ids[oi],
                        "row_index": oi,
                        "prompt_sha256": prompt_hashes[oi],
                        "samples": [
                            {"text": t, "finish_reason": r}
                            for t, r in zip(texts, reasons, strict=True)
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            raw_fh.flush()

        gen_t, gen_r = _run_rollout_generation(
            [prompts[i] for i in todo],
            model=model,
            samples=samples,
            cap_tokens=cap_tokens,
            opts=opts,
            on_done=_append,
        )
    for lp, oi in enumerate(todo):
        answers[oi], finish_reasons[oi] = gen_t[lp], gen_r[lp]
    return answers, finish_reasons, cached_count, len(todo)


def _run_grading_stage(
    rows: Sequence[Mapping[str, Any]],
    answers: Sequence[Sequence[str]],
    finish_reasons: Sequence[Sequence[str | None]],
    prompt_ids: Sequence[str],
    prompt_hashes: Sequence[str],
    *,
    work_path: Path | None,
    samples: int,
    grade_cfg: Mapping[str, Any],
    loaded_env: Any,
) -> tuple[list[list[float]], int, int]:
    scorer = grade_cfg["scorer"]
    reward_spec = grade_cfg["reward_spec"]
    env_spec = grade_cfg["env_spec"]
    answer_judge = grade_cfg["answer_judge"]
    judge_key = grade_cfg["answer_judge_key"]
    judge_effort = grade_cfg["judge_reasoning_effort"]

    def _score_subset(indices: Sequence[int]) -> list[list[float]]:
        s_rows = [rows[i] for i in indices]
        s_ans = [answers[i] for i in indices]
        s_res = [finish_reasons[i] for i in indices]
        if scorer is not None:
            return [[_as_finite_score(s) for s in grp] for grp in scorer(s_rows, s_ans)]
        r_sc = (
            _grade(
                reward_spec,
                s_rows,
                s_ans,
                chat=True,
                finish_reasons=s_res,
                answer_judge=answer_judge,
            )
            if reward_spec
            else None
        )
        e_sc = _grade_env(loaded_env, s_rows, s_ans) if loaded_env is not None else None
        return _combine_scores(r_sc, e_sc)

    if work_path is None:
        return _score_subset(list(range(len(rows)))), 0, len(rows)

    graded_path = work_path / "graded_prompts.jsonl"
    graded_cache, needs_repair = _load_filter_jsonl_cache(graded_path)
    if needs_repair:
        write_jsonl_safe(graded_path, list(graded_cache.values()))
    grade_keys = [
        _filter_grade_cache_key(
            prompt_sha256=phash,
            completions=answers[i],
            finish_reasons=finish_reasons[i],
            row=rows[i],
            grade_cfg=grade_cfg,
        )
        for i, phash in enumerate(prompt_hashes)
    ]
    rewards: list[list[float]] = [[] for _ in rows]
    cached = 0
    todo: list[int] = []
    for i, (pid, phash) in enumerate(zip(prompt_ids, prompt_hashes, strict=True)):
        gk = grade_keys[i]
        rec = graded_cache.get(pid) if gk is not None else None
        r_sc = rec.get("scores") if isinstance(rec, Mapping) else None
        if (
            gk is not None
            and isinstance(rec, Mapping)
            and rec.get("grade_key") == gk
            and rec.get("prompt_sha256") == phash
            and rec.get("reward") == reward_spec
            and rec.get("env") == env_spec
            and rec.get("answer_judge") == judge_key
            and rec.get("judge_reasoning_effort") == judge_effort
            and isinstance(r_sc, list)
            and len(r_sc) == samples
        ):
            rewards[i] = [_as_finite_score(s) for s in r_sc]
            cached += 1
        else:
            todo.append(i)

    if todo:
        cacheable = [i for i in todo if grade_keys[i] is not None]
        if cacheable:
            with graded_path.open("a", encoding="utf-8") as fh:
                for oi in cacheable:
                    grp = _score_subset([oi])[0]
                    rewards[oi] = grp
                    fh.write(
                        json.dumps(
                            {
                                "prompt_id": prompt_ids[oi],
                                "row_index": oi,
                                "prompt_sha256": prompt_hashes[oi],
                                "grade_key": grade_keys[oi],
                                "reward": reward_spec,
                                "env": env_spec,
                                "answer_judge": judge_key,
                                "judge_reasoning_effort": judge_effort,
                                "scores": [(float(s) if math.isfinite(s) else None) for s in grp],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fh.flush()
        for oi in (i for i in todo if grade_keys[i] is None):
            rewards[oi] = _score_subset([oi])[0]
    return rewards, cached, len(todo)


def _tally_and_write_filter_result(
    rows: Sequence[Mapping[str, Any]],
    rewards: Sequence[Sequence[float]],
    target: Path,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    samples = int(meta["samples"])
    min_pass = meta["min_pass"]
    max_pass = meta["max_pass"]
    pass_threshold = float(meta["pass_threshold"])
    histogram = {str(k): 0 for k in range(samples + 1)}
    kept: list[Mapping[str, Any]] = []
    d_fail = d_pass = d_band = d_unsc = zero_s = always_s = alike_n = alike_1 = alike_0 = 0
    eps = 1e-12
    banded = min_pass is not None or max_pass is not None

    for row, scores in zip(rows, rewards, strict=True):
        valid = [s for s in scores if math.isfinite(s)]
        if not valid:
            d_unsc += 1
            continue
        passes = sum(1 for s in valid if s >= pass_threshold)
        rate = passes / len(valid)
        histogram[str(passes)] = histogram.get(str(passes), 0) + 1
        zero_s += int(passes == 0)
        always_s += int(passes == len(valid))
        alike = len(set(valid)) == 1
        if alike:
            alike_n += 1
            alike_1 += int(valid[0] >= 1.0 - eps)
            alike_0 += int(valid[0] <= eps)
        if banded:
            keep = ((rate > 0.0) if min_pass is None else (rate + eps >= min_pass)) and (
                (rate < 1.0) if max_pass is None else (rate - eps <= max_pass)
            )
        else:
            keep = not alike
        if keep:
            kept.append(row)
        elif passes == 0:
            d_fail += 1
        elif passes == len(valid):
            d_pass += 1
        else:
            d_band += 1

    total_rows = len(rows)
    scored_rows = len(rows) - d_unsc
    record = {
        **meta,
        "status": "complete" if kept else "empty",
        "rule": "band" if banded else "variance",
        "total_rows": total_rows,
        "kept_rows": len(kept),
        "dropped_all_fail": d_fail,
        "dropped_all_pass": d_pass,
        "dropped_out_of_band": d_band,
        "dropped_unscored": d_unsc,
        "pass_count_histogram": histogram,
        "pass_rate_summary": {
            "zero_solve_fraction": (zero_s / scored_rows) if scored_rows else 0.0,
            "calibrated_fraction": (len(kept) / scored_rows) if scored_rows else 0.0,
            "always_solve_fraction": (always_s / scored_rows) if scored_rows else 0.0,
        },
        "kept": len(kept),
        "of": total_rows,
        "all_alike": alike_n,
        "always_solved": always_s if banded else alike_1,
        "never_solved": zero_s if banded else alike_0,
    }
    write_json_safe(filter_record(target), record, indent=1, sort_keys=False)
    if not kept:
        if banded:
            low = "above 0" if min_pass is None else f"at least {min_pass:g}"
            high = "below 1" if max_pass is None else f"at most {max_pass:g}"
            why = (
                f"0 of {total_rows} prompts were solved at a rate {low} and {high} (never "
                f"solved {d_fail}, always solved {d_pass}, outside the band {d_band}, not "
                f"scored {d_unsc})"
            )
        else:
            why = (
                f"0 of {total_rows} prompts got answers that scored differently: every answer "
                f"to each prompt earned the same reward (all 1 on {alike_1}, all 0 on "
                f"{alike_0}, all alike at another reward on {alike_n - alike_1 - alike_0}, "
                f"not scored {d_unsc})"
            )
        raise DataRefusal(
            f"{why}, so nothing was written to {target}; the counts are in {filter_record(target)}"
        )
    write_jsonl_safe(target, kept)
    return record


def filter_prompts(
    data: str | Path,
    *,
    model: str | None = None,
    reward: str | None = None,
    env: str | None = None,
    samples: int = 8,
    out: str | Path | None = None,
    work_dir: str | Path | None = None,
    stage: str = "all",
    **options: Any,
) -> dict[str, Any]:
    """Keep the rows of ``data`` that ``model`` can learn from, with optional 2-phase resume."""
    opts = pop_known_options(options, _FILTER_OPT_DEFAULTS, "filter_prompts")
    from actuator.data.rows import validate

    stage_norm = str(stage or "all").strip().lower()
    if stage_norm not in _FILTER_STAGES:
        raise DataRefusal(f"--stage {stage!r} is not valid; choose one of: all, generate, grade")
    if stage_norm in ("generate", "grade") and work_dir is None:
        raise DataRefusal(
            f"--stage {stage_norm} requires --work-dir DIR to store and resume staged rollouts"
        )
    if stage_norm in ("all", "grade") and out is None:
        raise DataRefusal(f"--stage {stage_norm} requires --out FILE")
    if samples < 2:
        raise DataRefusal(
            f"--samples {samples}: it takes at least 2 answers a prompt to see whether they differ"
        )
    _validate_pass_band(opts["min_pass"], opts["max_pass"], opts["pass_threshold"])

    cap_tokens = (
        opts["max_new_tokens"]
        if opts["max_new_tokens"] is not None
        else (opts["max_length"] if opts["max_length"] is not None else FILTER_TOKENS)
    )
    rec_max_len = opts["max_length"] if opts["max_length"] is not None else cap_tokens
    if cap_tokens < 1 or rec_max_len < 1:
        raise DataRefusal("--max-new-tokens / --max-length must be at least 1")
    if opts["batch_size"] is not None and opts["batch_size"] < 1:
        raise DataRefusal(f"--batch-size must be at least 1, not {opts['batch_size']}")

    reward_spec = reward.strip() if isinstance(reward, str) and reward.strip() else None
    env_spec = env.strip() if isinstance(env, str) and env.strip() else None
    if (
        stage_norm in ("all", "grade")
        and opts["scorer"] is None
        and reward_spec is None
        and env_spec is None
    ):
        raise DataRefusal("give --reward SPEC or --env SPEC (or both) to score each answer")

    work_path = Path(work_dir).expanduser() if work_dir is not None else None
    manifest_path = (work_path / "filter_manifest.json") if work_path is not None else None
    existing_manifest: dict[str, Any] | None = None
    if manifest_path is not None and manifest_path.is_file():
        try:
            loaded_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise DataRefusal(f"{manifest_path}: invalid JSON manifest: {exc}") from exc
        if not isinstance(loaded_m, dict):
            raise DataRefusal(
                (
                    f"{manifest_path}: invalid staging manifest (expected JSON object, got "
                    f"{type(loaded_m).__name__}). Use a fresh --work-dir."
                )
            )
        _validate_filter_manifest_complete(loaded_m, manifest_path)
        existing_manifest = loaded_m

    eff_model, model_src, model_rev, resolved_judge, judge_key, judge_effort = (
        _resolve_filter_model_and_judge(
            stage_norm, model, existing_manifest, work_path, manifest_path, opts
        )
    )
    rows = validate(data)
    if any(not isinstance(r.get("prompt"), str | list) for r in rows.rows):
        raise DataRefusal(f"{data}: every row needs a prompt for the model to answer")
    prompt_ids, prompt_hashes, dataset_fp = _filter_row_identities(rows.rows)
    effort_clean = (
        str(opts["reasoning_effort"]).strip()
        if opts["reasoning_effort"] and str(opts["reasoning_effort"]).strip()
        else None
    )
    manifest_payload = {
        "schema": FILTER_SCHEMA,
        "source": str(data),
        "model": eff_model,
        "model_source": model_src,
        "revision": model_rev,
        "samples": samples,
        "temperature": 1.0,
        "top_p": 1.0,
        "total_rows": len(rows.rows),
        "enable_thinking": opts["enable_thinking"],
        "reasoning_effort": effort_clean,
        "max_new_tokens": cap_tokens,
        "max_length": rec_max_len,
        "seed": int(opts["seed"]),
        "dataset_fingerprint": dataset_fp,
    }
    _check_manifest_match(existing_manifest, work_path, manifest_path, stage_norm, manifest_payload)

    if stage_norm in ("all", "grade") and opts["scorer"] is None and reward_spec is not None:
        from actuator.probes.reward import reward_problem, spec_problem

        problem = spec_problem(reward_spec) or reward_problem(reward_spec, rows.rows)
        if problem:
            raise DataRefusal(problem)
    target = Path(out) if out is not None else None
    if (
        stage_norm in ("all", "grade")
        and target is not None
        and (target.exists() or target.with_name(target.name + ".partial").exists())
    ):
        raise DataRefusal(f"{target} already exists; write the kept rows to a new file")

    loaded_env: Any = None
    if stage_norm in ("all", "grade") and opts["scorer"] is None and env_spec is not None:
        from actuator.probes.envs import load_environment

        try:
            loaded_env = load_environment(env_spec)
        except ActuatorRefusal as exc:
            raise DataRefusal(str(exc)) from exc

    try:
        answers, finish_reasons, cached_raw, gen_raw = _run_rollout_stage(
            [r["prompt"] for r in rows.rows],
            prompt_ids,
            prompt_hashes,
            work_path=work_path,
            stage_norm=stage_norm,
            existing_manifest=existing_manifest,
            manifest_payload=manifest_payload,
            opts=opts,
        )
        if stage_norm == "generate":
            assert work_path is not None
            return {
                "schema": FILTER_SCHEMA,
                "status": "generated",
                "stage": "generate",
                "source": str(data),
                "model_id": eff_model,
                "model": eff_model,
                "work_dir": str(work_path),
                "raw_rollouts_path": str(work_path / "raw_rollouts.jsonl"),
                "samples": samples,
                "max_length": rec_max_len,
                "max_new_tokens": cap_tokens,
                "enable_thinking": opts["enable_thinking"],
                "reasoning_effort": effort_clean,
                "seed": int(opts["seed"]),
                "total_rows": len(rows.rows),
                "cached_rows": cached_raw,
                "generated_rows": gen_raw,
                "dataset_fingerprint": dataset_fp,
            }
        scorer = opts["scorer"]
        scorer_key = (
            (
                f"{getattr(scorer, '__module__', '')}."
                f"{getattr(scorer, '__qualname__', getattr(scorer, '__name__', type(scorer).__name__))}"
            )
            if scorer is not None
            else ""
        )
        grade_cfg = {
            "reward_spec": reward_spec,
            "env_spec": env_spec,
            "answer_judge": resolved_judge,
            "answer_judge_key": judge_key,
            "judge_reasoning_effort": judge_effort,
            "scorer": scorer,
            "scorer_key": scorer_key,
        }
        rewards, cached_graded, newly_graded = _run_grading_stage(
            rows.rows,
            answers,
            finish_reasons,
            prompt_ids,
            prompt_hashes,
            work_path=work_path,
            samples=samples,
            grade_cfg=grade_cfg,
            loaded_env=loaded_env,
        )
    finally:
        if loaded_env is not None and callable(getattr(loaded_env, "close", None)):
            loaded_env.close()

    if len(rewards) != len(rows.rows):
        raise DataRefusal(f"scorer returned {len(rewards)} score groups for {len(rows.rows)} rows")
    assert target is not None
    return _tally_and_write_filter_result(
        rows.rows,
        rewards,
        target,
        {
            "schema": FILTER_SCHEMA,
            "stage": stage_norm,
            "source": str(data),
            "model_id": eff_model,
            "model": eff_model,
            "max_length": rec_max_len,
            "max_new_tokens": cap_tokens,
            "enable_thinking": opts["enable_thinking"],
            **({"reasoning_effort": effort_clean} if effort_clean is not None else {}),
            **({"work_dir": str(work_path)} if work_path is not None else {}),
            **({"answer_judge": judge_key} if judge_key else {}),
            "samples": samples,
            "min_pass": opts["min_pass"],
            "max_pass": opts["max_pass"],
            "pass_threshold": opts["pass_threshold"],
            "reward": reward_spec,
            "env": env_spec,
            "seed": int(opts["seed"]),
            "cached_rollout_rows": cached_raw,
            "generated_rollout_rows": gen_raw,
            "cached_graded_rows": cached_graded,
            "newly_graded_rows": newly_graded,
        },
    )


filter_by_pass_rate = filter_prompts


def _filter_from_spec(spec_file: str) -> int:
    from actuator.errors import ActuatorRefusal, plain_error, refusal_record

    spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
    outcome_file = Path(spec.pop("outcome"))
    try:
        record = filter_prompts(spec.pop("data"), **spec)
    except ActuatorRefusal as exc:
        refused = str(exc)
        failure = exc
    except Exception as exc:
        refused = plain_error(exc)
        failure = exc
        if refused is None:
            raise
    else:
        outcome_file.write_text(json.dumps({"record": record}), encoding="utf-8")
        return 0
    outcome_file.write_text(
        json.dumps(
            {
                "refused": refused,
                "refusal": refusal_record(failure),
                "data": isinstance(failure, DataRefusal),
            }
        ),
        encoding="utf-8",
    )
    return 2
