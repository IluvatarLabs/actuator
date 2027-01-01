"""``actuator data filter``: keep prompts a model solves sometimes, with optional 2-stage caching."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.data.rows import conversational, validate
from actuator.data.rows.types import DataRefusal
from actuator.data.synth import Answer, digest, in_process, refuse_existing, served, some
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import DEFAULT_BATCH_SIZE
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl
from actuator.io.safe_tree import sha256_file
from actuator.probes.envs import load_environment
from actuator.probes.reward import _entries, _file_entry, reward_functions, reward_problem
from actuator.probes.reward import spec_problem as reward_spec_problem
from actuator.probes.verifiers.answer_judge import connect_answer_judge
from actuator.recipes.schema import hub_source

FILTER_SCHEMA = "actuator.data-filter/v1"
FILTER_SAMPLES = 8
FILTER_TOKENS = 512
SOLVED = 0.5
DEFAULT_SERVER = "http://127.0.0.1:8000"
_STAGES = ("all", "generate", "grade")
_HOW_ANSWERED = (
    "max_new_tokens",
    "enable_thinking",
    "reasoning_effort",
    "temperature",
    "top_p",
    "seed",
)
_NOT_COLUMNS = ("prompt", "prompts", "completion", "completions", "completion_ids")


@dataclass(frozen=True)
class FilterOptions:
    model: str | None = None
    reward: str | None = None
    env: str | None = None
    samples: int = FILTER_SAMPLES
    out: str | None = None
    work_dir: str | None = None
    stage: str = "all"
    min_pass: float | None = None
    max_pass: float | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    max_new_tokens: int | None = None
    max_length: int | None = None
    use_vllm: bool = False
    vllm_url: str | None = None
    batch_size: int | None = None
    answer_judge: str | None = None
    judge_reasoning_effort: str | None = None
    quantization: str | None = None
    seed: int = 0


def filter_record(out: str | Path) -> Path:
    return Path(f"{out}.filter.json")


def _finite(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return math.nan
    return num if math.isfinite(num) else math.nan


class Scorer:
    """Scores answers as GRPO would: reward sum, environment score, or the lower of the two."""

    def __init__(
        self, rows: Sequence[Mapping[str, Any]], reward: str | None, env: str | None, judge: Any
    ) -> None:
        self.rewards: list[tuple[Any, float]] = []
        self.judge = judge
        if reward:
            problem = reward_spec_problem(reward) or reward_problem(reward, rows)
            if problem:
                raise DataRefusal(problem)
            functions, weights = reward_functions(reward, rows)
            self.rewards = list(zip(functions, weights or [1.0] * len(functions), strict=True))
        self.environment = load_environment(env) if env else None

    def close(self) -> None:
        close = getattr(self.environment, "close", None)
        if callable(close):
            close()

    def _columns(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Any]]:
        names = dict.fromkeys(name for row in rows for name in row if name not in _NOT_COLUMNS)
        return {name: [row.get(name) for row in rows] for name in names}

    def __call__(
        self, rows: Sequence[Mapping[str, Any]], answers: Sequence[Sequence[Answer]]
    ) -> list[list[float]]:
        flat = [answer for group in answers for answer in group]
        repeated = [row for row, group in zip(rows, answers, strict=True) for _ in group]
        groups = [num for num, group in enumerate(answers) for _ in group]
        scored: list[list[float]] = []
        if self.rewards and flat:
            asked = [conversational(dict(row), "prompt-only") for row in repeated]
            reasons = [a.finish_reason for a in flat]
            given: dict[str, Any] = {
                "prompts": [r["prompt"] for r in asked],
                "completions": [[{"role": "assistant", "content": a.text}] for a in flat],
                **self._columns(asked),
                "completion_ids": [[] for _ in flat],
                "group_id": groups,
                "group_ids": groups,
                "finish_reason": reasons,
                "finish_reasons": reasons,
                "truncated": [str(r).lower() == "length" for r in reasons],
                "log_metric": lambda *_a, **_k: None,
                "log_extra": lambda *_a, **_k: None,
                **({"answer_judge": self.judge} if self.judge is not None else {}),
            }
            totals = [math.nan] * len(flat)
            for fn, weight in self.rewards:
                takes = inspect.signature(fn).parameters.values()
                named = (
                    set(given)
                    if any(p.kind is p.VAR_KEYWORD for p in takes)
                    else ({p.name for p in takes} | {"prompts", "completions"})
                )
                res = fn(**{k: v for k, v in given.items() if k in named})
                if inspect.isawaitable(res):
                    res = asyncio.run(res)
                for i, sc in enumerate(map(_finite, res)):
                    if math.isfinite(sc):
                        totals[i] = weight * sc + (totals[i] if math.isfinite(totals[i]) else 0.0)
            scored.append(totals)
        if self.environment is not None and flat:
            env_scores = self.environment.reward_func()(
                completions=[a.text for a in flat],
                prompts=[r["prompt"] for r in repeated],
                **self._columns(repeated),
            )
            if len(env_scores) != len(flat):
                raise DataRefusal(
                    f"environment scorer returned {len(env_scores)} scores for {len(flat)} rollouts"
                )
            scored.append(env_scores)
        each = [[_finite(v) for v in vals] for vals in zip(*scored, strict=True)]
        lowest = iter([math.nan if any(map(math.isnan, v)) else min(v) for v in each])
        return [[next(lowest) for _ in group] for group in answers]


class _Kept:
    """Append-only resumable per-prompt cache keyed by prompt id and content digest."""

    def __init__(
        self, path: Path | None, name: str, keys: Sequence[Mapping[str, Any]], *, mend: bool = True
    ) -> None:
        self.path = path
        self.name = name
        self.keys = keys
        records: dict[str, dict[str, Any]] = {}
        if path is not None and path.is_file():
            *lines, tail = path.read_bytes().split(b"\n")
            parsed = []
            for num, line in enumerate(lines, 1):
                if line.strip():
                    try:
                        parsed.append(json.loads(line))
                    except ValueError as exc:
                        raise DataRefusal(f"{path}:{num} is corrupted: {exc}") from exc
            if tail:
                with suppress(ValueError):
                    parsed.append(json.loads(tail))
                if mend:
                    atomic_write_jsonl(path, parsed, mode=0o644)
            records = {str(r.get("prompt_id")): r for r in parsed}
        self.values = [
            rec[name] if k.items() <= rec.items() else None
            for k, rec in ((k, records.get(k["prompt_id"], {})) for k in keys)
        ]
        self.waiting = [i for i, v in enumerate(self.values) if v is None]
        self.cached = len(self.values) - len(self.waiting)

    def add(self, i: int, value: list[Any], **about: Any) -> None:
        self.values[i] = value
        if self.path is not None:
            record = {**self.keys[i], "row_index": i, **about, self.name: value}
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


class _Run:
    def __init__(self, data: str | Path, asked: FilterOptions) -> None:
        self.asked = asked
        self.stage = str(asked.stage or "all").strip().lower()
        _check(self.stage, asked)
        self.folder = Path(asked.work_dir).expanduser() if asked.work_dir else None
        read = validate(data)
        if read.auto_mapped:
            read = validate(data, prefer="grpo")
        self.rows = read.rows
        if any(not isinstance(r.get("prompt"), str | list) for r in self.rows):
            raise DataRefusal(f"{data}: every row needs a prompt for the model to answer")
        ids = [str(r.get("prompt_id") or r.get("id") or "").strip() for r in self.rows]
        if not all(ids) or len(set(ids)) < len(ids):
            ids = [f"row_{i:05d}" for i in range(len(ids))]
        named = list(zip(ids, [digest(r["prompt"]) for r in self.rows], strict=True))
        self.keys = [{"prompt_id": n, "prompt_sha256": sha} for n, sha in named]
        earlier = self._earlier_run()
        model = (asked.model or "").strip() or str((earlier or {}).get("model") or "")
        if not model:
            raise DataRefusal(f"--stage {self.stage} requires --model MODEL")
        source, revision = hub_source(model)
        tokens = asked.max_new_tokens or asked.max_length or FILTER_TOKENS
        self.manifest = {
            "schema": FILTER_SCHEMA,
            "source": str(data),
            "model": model,
            "model_source": source,
            "revision": revision,
            "samples": asked.samples,
            "temperature": 1.0,
            "top_p": 1.0,
            "total_rows": len(self.rows),
            "enable_thinking": asked.enable_thinking,
            "reasoning_effort": (asked.reasoning_effort or "").strip() or None,
            "max_new_tokens": tokens,
            "max_length": asked.max_length or tokens,
            "seed": asked.seed,
            "dataset_fingerprint": digest(named),
        }
        if earlier is None:
            return
        if self.stage == "grade":
            self.manifest |= {k: earlier.get(k) for k in (*_HOW_ANSWERED, "max_length")}
        for k in ("dataset_fingerprint", "samples", "model_source", "revision", *_HOW_ANSWERED):
            if earlier.get(k) != self.manifest[k]:
                raise DataRefusal(
                    f"{self.folder} holds a run with another {k} ({earlier.get(k)!r}, not "
                    f"{self.manifest[k]!r}); use a fresh --work-dir."
                )

    def file(self, name: str) -> Path | None:
        return self.folder and self.folder / name

    def _earlier_run(self) -> dict[str, Any] | None:
        path = self.file("filter_manifest.json")
        if path is None:
            return None
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise DataRefusal(f"{path} is not valid JSON: {exc}") from exc
        if self.stage == "grade":
            raise DataRefusal(f"{path} is missing; run --stage generate --work-dir first.")
        rollouts = self.file("raw_rollouts.jsonl")
        if rollouts and rollouts.is_file() and rollouts.stat().st_size:
            raise DataRefusal(
                f"{rollouts} has no filter_manifest.json beside it to say how its answers were "
                "made; remove it or use a fresh --work-dir."
            )
        return None

    def _asked(self, prompts: list[Any], together: int) -> Iterator[tuple[int, list[Answer]]]:
        how = self.manifest
        if not prompts:
            return
        if self.asked.use_vllm or self.asked.vllm_url:
            key = (os.environ.get("VLLM_API_KEY") or "").strip() or None
            settings = {
                "model": how["model"],
                "temperature": how["temperature"],
                "top_p": how["top_p"],
                "n": how["samples"],
                "max_tokens": how["max_new_tokens"],
                **some(reasoning_effort=how["reasoning_effort"]),
            }
            url = (self.asked.vllm_url or "").strip() or DEFAULT_SERVER
            try:
                ask = served(
                    url,
                    settings,
                    thinking=self.asked.enable_thinking,
                    headers={"Authorization": f"Bearer {key}"} if key else None,
                    max_retries=0,
                )
            except ActuatorRefusal as exc:
                if "allow_insecure_http=True" in str(exc):
                    raise DataRefusal(
                        f"{url}: refused sending VLLM_API_KEY over plaintext http:// to a "
                        "non-loopback host. Use https://, or forward the port over SSH "
                        "(e.g. `ssh -L 8000:127.0.0.1:8000 <host>`) and pass "
                        "`--vllm-url http://127.0.0.1:8000`."
                    ) from None
                if exc.facts.get("classification") == "private":
                    raise DataRefusal(
                        f"{url}: refused connecting directly to a private network address. "
                        "Forward the server over SSH (e.g. `ssh -L 8000:127.0.0.1:8000 <host>`) "
                        "and pass `--vllm-url http://127.0.0.1:8000`."
                    ) from None
                raise
            with ThreadPoolExecutor(min(together, len(prompts))) as pool:
                fut = {pool.submit(ask, p, how["seed"] + i): i for i, p in enumerate(prompts)}
                for done in as_completed(fut):
                    yield fut[done], done.result()
            return
        from actuator.adapters.inference.transformers import GRPO_SAMPLING

        answers = in_process(
            how["model"],
            prompts,
            how["max_new_tokens"],
            batch_size=together,
            sampling=GRPO_SAMPLING,
            enable_thinking=self.asked.enable_thinking,
            reasoning_effort=how["reasoning_effort"],
            quantization=self.asked.quantization,
        )
        for start in range(0, len(prompts), together):
            batch = prompts[start : start + together]
            yield from enumerate(answers(batch, how["seed"] + start, how["samples"]), start)

    def answers(self) -> tuple[list[list[Answer]], int]:
        path = self.file("raw_rollouts.jsonl")
        kept = _Kept(path, "samples", self.keys, mend=self.stage != "grade")
        waiting = kept.waiting
        if waiting and self.stage == "grade":
            raise DataRefusal(
                f"{path}: {len(waiting)} of {len(self.rows)} prompt(s) have no answers; run "
                f"--stage generate --work-dir {self.folder} first."
            )
        if waiting and self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.folder / "filter_manifest.json", self.manifest, mode=0o644)
        together = self.asked.batch_size or DEFAULT_BATCH_SIZE
        for done, (num, ans) in enumerate(
            self._asked([self.rows[i]["prompt"] for i in waiting], together), 1
        ):
            kept.add(waiting[num], [a._asdict() for a in ans])
            if done % together == 0 or done == len(waiting):
                print(
                    f"answered {done} of {len(waiting)} prompts ({len(ans)} samples each)",
                    flush=True,
                )
        return [
            [Answer(s["text"], s.get("finish_reason")) for s in v] for v in kept.values
        ], kept.cached

    def scores(
        self, answers: list[list[Answer]], scorer: Scorer, how: Mapping[str, Any]
    ) -> tuple[list[list[float]], int]:
        rewards = []
        for entry, _w in _entries(how["reward"]) if how["reward"] else ():
            found = _file_entry(entry)
            rewards.append((entry, sha256_file(found[0]) if found else None))
        keys = [
            {
                **k,
                "grade_key": digest(
                    [how, rewards, grp, {c: v for c, v in r.items() if c != "prompt"}]
                ),
            }
            for k, r, grp in zip(self.keys, self.rows, answers, strict=True)
        ]
        kept = _Kept(self.file("graded_prompts.jsonl"), "scores", keys)
        for start in range(0, len(kept.waiting), DEFAULT_BATCH_SIZE):
            batch = kept.waiting[start : start + DEFAULT_BATCH_SIZE]
            scored = scorer([self.rows[i] for i in batch], [answers[i] for i in batch])
            for i, grp in zip(batch, scored, strict=True):
                kept.add(i, [None if math.isnan(s) else s for s in grp], **how)
        return [[_finite(s) for s in grp] for grp in kept.values], kept.cached


def _check(stage: str, asked: FilterOptions) -> None:
    low = 0.0 if asked.min_pass is None else asked.min_pass
    high = 1.0 if asked.max_pass is None else asked.max_pass
    if stage not in _STAGES:
        raise DataRefusal(f"--stage {asked.stage!r} is not one of: {', '.join(_STAGES)}")
    if stage != "all" and not asked.work_dir:
        raise DataRefusal(f"--stage {stage} requires --work-dir DIR")
    if stage != "generate" and not asked.out:
        raise DataRefusal(f"--stage {stage} requires --out FILE")
    if stage != "generate" and not asked.reward and not asked.env:
        raise DataRefusal("give --reward SPEC or --env SPEC (or both) to score each answer")
    for name, floor in (
        ("samples", 2),
        ("max_new_tokens", 1),
        ("max_length", 1),
        ("batch_size", 1),
    ):
        value = getattr(asked, name)
        if value is not None and value < floor:
            raise DataRefusal(f"--{name.replace('_', '-')} must be at least {floor}, not {value}")
    if not 0.0 <= low <= high <= 1.0:
        raise DataRefusal(f"--min-pass {low} and --max-pass {high} must be 0 to 1, in that order")
    if (low == 1.0 and asked.max_pass is None) or (high == 0.0 and asked.min_pass is None):
        raise DataRefusal("that pass band is empty: give both --min-pass and --max-pass")


def _counted(scores: Sequence[Sequence[float]], asked: FilterOptions) -> tuple[list[int], dict]:
    banded = asked.min_pass is not None or asked.max_pass is not None
    kept: list[int] = []
    count: Counter[str] = Counter()
    solved: Counter[int] = Counter()
    for i, group in enumerate(scores):
        valid = [s for s in group if math.isfinite(s)]
        if not valid:
            count["unscored"] += 1
            continue
        passes = sum(s >= SOLVED for s in valid)
        rate = passes / len(valid)
        solved[passes] += 1
        count["never"] += rate == 0
        count["always"] += rate == 1
        alike = min(valid) == max(valid)
        count["alike"] += alike
        count["alike1"] += alike and valid[0] >= 1
        count["alike0"] += alike and valid[0] <= 0
        above = rate > 0.0 if asked.min_pass is None else rate + 1e-12 >= asked.min_pass
        below = rate < 1.0 if asked.max_pass is None else rate - 1e-12 <= asked.max_pass
        if (above and below) if banded else not alike:
            kept.append(i)
        else:
            count["drop0" if rate == 0 else "drop1" if rate == 1 else "band"] += 1
    scored = max(1, len(scores) - count["unscored"])
    return kept, {
        "status": "complete" if kept else "empty",
        "rule": "band" if banded else "variance",
        "total_rows": len(scores),
        "kept_rows": len(kept),
        "dropped_all_fail": count["drop0"],
        "dropped_all_pass": count["drop1"],
        "dropped_out_of_band": count["band"],
        "dropped_unscored": count["unscored"],
        "pass_count_histogram": {str(n): solved[n] for n in range(asked.samples + 1)},
        "pass_rate_summary": {
            "zero_solve_fraction": count["never"] / scored,
            "calibrated_fraction": len(kept) / scored,
            "always_solve_fraction": count["always"] / scored,
        },
        "kept": len(kept),
        "of": len(scores),
        "all_alike": count["alike"],
        "always_solved": count["always" if banded else "alike1"],
        "never_solved": count["never" if banded else "alike0"],
    }


def pass_band(asked: FilterOptions) -> str:
    low = "above 0" if asked.min_pass is None else f"at least {asked.min_pass:g}"
    high = "below 1" if asked.max_pass is None else f"at most {asked.max_pass:g}"
    return f"{low} and {high}"


def filter_summary(record: Mapping[str, Any], asked: FilterOptions) -> tuple[str, list[str]]:
    if record["rule"] == "band":
        kept = f"the ones {record['model']} solves at a rate {pass_band(asked)}"
        left = [
            f"{record['dropped_all_pass']} always solved",
            f"{record['dropped_all_fail']} never solved",
        ]
        if record["dropped_out_of_band"]:
            left.append(f"{record['dropped_out_of_band']} solved at a rate outside the band")
    else:
        kept = f"the ones whose answers from {record['model']} scored differently"
        ones = record["always_solved"]
        zeros = record["never_solved"]
        other = record["all_alike"] - ones - zeros
        extra = f", {other} the same other score every time" if other else ""
        left = [
            f"{record['all_alike']} whose answers all scored the same ({ones} scored 1 every "
            f"time, {zeros} scored 0 every time{extra})"
        ]
    if record["dropped_unscored"]:
        left.append(f"{record['dropped_unscored']} whose answers could not be scored")
    return kept, left


def filter_prompts(data: str | Path, asked: FilterOptions) -> dict[str, Any]:
    run = _Run(data, asked)
    policy = run.manifest["model"]
    if run.stage == "generate":
        answers, cached = run.answers()
        return {
            **run.manifest,
            "status": "generated",
            "stage": "generate",
            "model_id": policy,
            "work_dir": str(run.folder),
            "raw_rollouts_path": str(run.file("raw_rollouts.jsonl")),
            "cached_rows": cached,
            "generated_rows": len(answers) - cached,
        }
    how = {
        "reward": asked.reward,
        "env": asked.env,
        "answer_judge": "",
        "judge_reasoning_effort": (asked.judge_reasoning_effort or "").strip() or None,
    }
    judge = None
    if asked.answer_judge:
        judge = connect_answer_judge(
            asked.answer_judge.strip(),
            policy_model=policy,
            reasoning_effort=how["judge_reasoning_effort"],
        )
        how["answer_judge"] = (
            f"{judge.model_name}@{judge.config.base_url or judge.config.provider_kind}"
        )
    target = Path(str(asked.out))
    refuse_existing(target.parent, target.name)
    scorer = Scorer(run.rows, asked.reward, asked.env, judge)
    try:
        answers, cached = run.answers()
        scores, graded = run.scores(answers, scorer, how)
    finally:
        scorer.close()
    kept, counts = _counted(scores, asked)
    record = {
        **{k: v for k, v in run.manifest.items() if k not in ("total_rows", "dataset_fingerprint")},
        "stage": run.stage,
        "model_id": policy,
        **some(work_dir=run.folder and str(run.folder), answer_judge=how["answer_judge"]),
        "min_pass": asked.min_pass,
        "max_pass": asked.max_pass,
        "pass_threshold": SOLVED,
        "reward": asked.reward,
        "env": asked.env,
        "cached_rollout_rows": cached,
        "generated_rollout_rows": len(answers) - cached,
        "cached_graded_rows": graded,
        "newly_graded_rows": len(scores) - graded,
        **counts,
    }
    beside = filter_record(target)
    atomic_write_json(beside, record, indent=1, mode=0o644)
    if not kept:
        kept_desc, left = filter_summary(record, asked)
        raise DataRefusal(
            f"0 of {counts['of']} prompts matched {kept_desc} ({', '.join(left)}); "
            f"nothing written, counts in {beside}"
        )
    atomic_write_jsonl(target, [run.rows[i] for i in kept], mode=0o644)
    return record


def filter_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return filter_prompts(spec.pop("data"), FilterOptions(**spec))
