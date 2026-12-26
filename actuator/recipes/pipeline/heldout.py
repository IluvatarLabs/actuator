"""Held-out data splits, pre-flight environment/difficulty checks, and pre-run summaries."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.data import rows as data
from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.generate import FILTER_TOKENS, filter_record
from actuator.errors import ActuatorRefusal
from actuator.eval import heldout as heldout_check, judge_llm
from actuator.eval.providers import is_qwen3guard_model
from actuator.eval.spec import CANARY, HELDOUT, canary_as_check, lm_eval_task
from actuator.io.safe_tree import sha256_file
from actuator.probes import judge as reward_judge
from actuator.probes.envs import load_environment
from actuator.probes.integrity import run_env_integrity_check
from actuator.recipes.pipeline import types as flow
from actuator.recipes.schema import MANAGED_ENV_PREFIXES, TRAINED, ApplianceRecipe
from actuator.runtime._process import ask_module

SPLIT_ENV = "ACTUATOR_SPLIT"
PRE_FLIGHT_FILE = "pre_flight.json"
UNFILTERED_TRAIN = "train.unfiltered.jsonl"
SELECT_BEST_ROWS = 10
_LOOPBACK = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
_ROW_SETTING_CODES = ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs")
_NO_REWARD = "the examples are prompts without answers and the recipe names no reward"


@dataclass(frozen=True)
class HeldOut:
    """The split a run will write, or why it makes none."""

    source: str
    rows: Any = None
    parts: Mapping[str, list[int]] | None = None
    fractions: Mapping[str, float] | None = None
    advisory: str | None = None
    deferred: bool = False
    write: bool = True

    def counts(self) -> dict[str, int] | None:
        if self.rows is None or self.parts is None:
            return None
        total = len(self.rows.rows)
        kept = len({i for part in self.parts.values() for i in part})
        return {
            **{k: len(v) for k, v in self.parts.items()},
            "rows": total,
            "copies_set_aside": total - kept,
        }


def asked_check(recipe: ApplianceRecipe) -> str | None:
    if recipe.eval.mode == "none":
        return None
    if HELDOUT in recipe.probes:
        return "The check on held-back examples (`eval.checks: heldout`)"
    if recipe.eval.heldout_fraction is not None:
        return f"The check on held-back examples (`eval.heldout_fraction: {recipe.eval.heldout_fraction:g}`)"
    judge = comparing_judge(recipe)
    return f"The judge the recipe names ({judge})" if judge else None


def comparing_judge(recipe: ApplianceRecipe) -> str | None:
    return (
        None
        if recipe.eval.safety_audit and is_qwen3guard_model(recipe.eval.judge or "")
        else recipe.eval.judge
    )


def unmade_check(recipe: ApplianceRecipe) -> str | None:
    if CANARY in recipe.probes:
        return canary_as_check("`eval.checks`", "remove it, and set `eval.canary: true`")
    mode = recipe.eval.mode
    if mode != "fast":
        asked = {
            "eval.canary": recipe.canary_suites,
            "eval.safety_audit": recipe.eval.safety_audit,
            "eval.epistemic": recipe.eval.epistemic,
        }
        path = next((k for k, on in asked.items() if on), None)
        if path:
            does = "makes no check" if mode == "none" else "judges the saved files only"
            return (
                f"`{path}` needs the fast check, and `eval.mode: {mode}` {does}. "
                f"Set `eval.mode: fast` to have it made, or remove `{path}`."
            )
    tasks = [p for p in recipe.probes if lm_eval_task(p) is not None] if mode == "fast" else []
    if tasks:
        return f"`eval.checks`: {', '.join(tasks)} runs on the saved model only. Set `eval.mode: strict`, or remove it."
    return None


def effective_reward(recipe: ApplianceRecipe) -> str | None:
    reward = recipe.transform.reward
    env = str(recipe.transform.environment or "").strip()
    if not env.lower().startswith("env:"):
        return reward
    entries = [e.strip() for e in str(reward or "").split(",")]
    if any(e == env or e.startswith((f"{env}:", f"{env}=")) for e in entries):
        return str(reward)
    return f"{env},{reward}" if reward else env


def _environment_rows(recipe: ApplianceRecipe) -> list[dict[str, Any]]:
    env = str(recipe.transform.environment or "").strip()
    if env.lower().startswith("env:"):
        with contextlib.suppress(ActuatorRefusal, ImportError, KeyError, ValueError):
            loaded = load_environment(env)
            if not getattr(loaded, "multi_turn", False):
                return [dict(r) for r in loaded.dataset_rows()]
    return []


def query_group_by(kind: str, rows: Sequence[Any]) -> str | None:
    if kind not in ("embed", "rerank") or not rows:
        return None
    has_q = all(isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in rows)
    return "query" if has_q else None


def _cut(
    recipe: ApplianceRecipe, read: Any, label: str, *, tasks: bool = False, dev: float | None = None
) -> tuple[dict[str, list[int]] | None, dict[str, float], str | None]:
    least = heldout_check.MIN_HELDOUT_ROWS
    distinct = data.distinct_examples(read.rows, read.shape)
    declared = recipe.eval.heldout_fraction
    held = heldout_check.held_back(distinct, declared)
    note = None
    if declared is not None and held and held > round(distinct * declared):
        note = (
            f"`eval.heldout_fraction: {declared:g}` is below the {least} rows a verdict needs, "
            f"so {held} of {distinct:,} distinct examples are held back."
        )
    if tasks and not held and declared is None and distinct >= least * 2:
        held = least
    fractions = {"dev": dev or 0.0, "unseen": held / distinct if held else float(declared or 0.0)}
    if recipe.trainer_settings.select_best and (not tasks or distinct >= SELECT_BEST_ROWS):
        if distinct < SELECT_BEST_ROWS:
            msg = f"`training.select_best` needs {SELECT_BEST_ROWS} distinct examples, and {label} has {distinct}."
            raise flow.not_run(msg)
        dev = SPLIT_DEFAULTS["dev"] if dev is None else dev
        most = (distinct - round(distinct * dev) - 1) / distinct
        unseen = max(min(fractions["unseen"] or SPLIT_DEFAULTS["unseen"], most), 1.0 / distinct)
        fractions = {"dev": dev, "unseen": unseen}
    elif not held and declared is None:
        why = f"{label} has {distinct} distinct examples, and a verdict takes at least {heldout_check.MIN_SPLIT_ROWS}"
        return None, fractions, why
    try:
        group = query_group_by(recipe.transform.kind, read.rows)
        unseen_f = fractions["unseen"]
        if group is not None:
            queries = len({str(r["query"]).strip() for r in read.rows})
            if queries >= 10 and round(queries * unseen_f) < least:
                unseen_f = min(0.3, least / queries)
        kw = {
            "seed": recipe.run.seed,
            "dev": fractions["dev"],
            "unseen": unseen_f,
            "group_by": group,
        }
        return data.split(read.rows, shape=read.shape, **kw), fractions, note
    except data.DataRefusal:
        return None, fractions, f"its {distinct} distinct examples are too few to hold some back"


def _refuse_row_settings(recipe: ApplianceRecipe, rows: Sequence[Any]) -> None:
    s = recipe.trainer_settings
    kind = recipe.transform.kind
    asks = any(
        data.clean_chat_template_kwargs(r["chat_template_kwargs"])
        for r in rows
        if isinstance(r, Mapping) and r.get("chat_template_kwargs") is not None
    )
    ok = data.supports_per_row_chat_template_kwargs(
        kind, engine=s.engine, distill_on_policy=bool(s.distill_on_policy)
    )
    if asks and not ok:
        msg = f"Per-row chat_template_kwargs unsupported by {kind!r} on {s.engine!r}."
        raise data.DataRefusal(msg, code="unsupported_chat_template_kwargs")


def hold_back(
    recipe: ApplianceRecipe,
    read: Any,
    source: str,
    *,
    writes: bool = True,
    dev: float | None = None,
    may_call: bool = False,
) -> HeldOut:
    everything = {"train": list(range(len(read.rows))), "unseen": []}
    whole = HeldOut(source, read, everything, {"dev": 0.0, "unseen": 0.0}, write=writes)
    asked = asked_check(recipe)
    if recipe.eval.mode == "none":
        if recipe.trainer_settings.select_best:
            why = "`training.select_best` needs held-back rows, and `eval.mode: none` keeps none"
            raise flow.not_run(f"{why}. Leave out one of them.")
        return whole
    parts = None
    t = recipe.transform
    why = None
    if (
        t.kind != "reward"
        and heldout_check.METRICS.get(read.shape) == "reward"
        and not t.environment
    ):
        if t.reward is None:
            why = _NO_REWARD
        elif not (may_call or asked is not None):
            outside = _outside_judges(t.reward)
            if outside:
                why = f"the check would call {', '.join(outside)}, and the recipe asks for no judged check"
    if why is None:
        parts, fractions, why = _cut(recipe, read, source, tasks=read.shape == "tasks", dev=dev)
    if parts is not None:
        return HeldOut(source, read, parts, fractions, why)
    if asked is not None or recipe.trainer_settings.select_best:
        add = "Name a reward (`transform.reward`)" if why == _NO_REWARD else "Add examples"
        what = asked or "`training.select_best`"
        raise flow.not_run(f"{what} needs held-back examples, and {why}. {add}, or remove it.")
    advisory = f"No check: {why}, so this run cannot say whether the model improved."
    return replace(whole, advisory=advisory) if writes else HeldOut(source, advisory=advisory)


def plan_held_out(recipe: ApplianceRecipe, *, read_hub: bool = True) -> HeldOut | None:
    t = recipe.transform
    if t.kind in ("mopd", *flow.HEADS):
        return None
    if t.dataset is None:
        rows = _environment_rows(recipe) if recipe.eval.mode != "none" else []
        if not rows:
            return None
        source = str(t.environment).strip()
        sha = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
        read = data.Validated(path=Path(source), sha256=sha, shape="prompt-only", rows=rows)
        if t.system_prompt:
            read = data.with_system_prompt(read, t.system_prompt)
        parts, fractions, note = _cut(recipe, read, source, tasks=True)
        return None if parts is None else HeldOut(source, read, parts, fractions, note)
    asked = asked_check(recipe)
    named = data.split_parts(t.dataset)
    if named is not None:
        train = Path(named["train"])
        try:
            _refuse_row_settings(recipe, data.validate(train, prefer=t.kind).rows)
        except data.DataRefusal as exc:
            if exc.code in _ROW_SETTING_CODES:
                raise
        written = flow.read_json(train.parent / "split.json") or {}
        if t.system_prompt and written.get("system_prompt") != t.system_prompt:
            raise flow.not_run(
                f"The split {train} was not written with this transform.system_prompt. "
                "Name the unsplit data, or remove the prompt."
            )
        if asked is not None and not named["unseen"].read_text(encoding="utf-8").strip():
            raise flow.not_run(f"{asked} needs held-back examples, and {t.dataset} has none.")
        return None
    checks = recipe.eval.mode != "none" or bool(recipe.trainer_settings.select_best)
    writes = (
        recipe.trainer_settings.engine == "mlx" or bool(t.system_prompt) or has_pre_flight(recipe)
    )
    local = flow.local_dataset_path(t.dataset)
    if not (checks or writes) and (local is None or not local.is_file()):
        return None
    if local is not None and not local.is_file():
        raise flow.not_run(f"`transform.dataset`: {local} is a folder, not a file of examples.")
    source = str(t.dataset if local is None else local.resolve())
    if local is None and not read_hub:
        return HeldOut(source, deferred=True)
    try:
        read = (data.hub_validated if local is None else data.validate)(
            local or t.dataset, prefer=t.kind
        )
        _refuse_row_settings(recipe, read.rows)
        if t.kind == "distill" and recipe.trainer_settings.distill_on_policy:
            read = data.prompted(read)
        if t.system_prompt:
            read = data.with_system_prompt(read, t.system_prompt)
    except data.DataRefusal as exc:
        if exc.code in _ROW_SETTING_CODES:
            raise
        reason = str(exc).rstrip(".")
        if not checks and not writes:
            return None
        if asked is not None:
            raise flow.not_run(f"{asked} could not read {t.dataset}: {reason}.") from None
        if writes or recipe.trainer_settings.select_best:
            raise flow.not_run(f"`transform.dataset`: {reason}.") from None
        return HeldOut(
            source,
            advisory=f"No check: the examples could not be read to hold some back ({reason}).",
        )
    return hold_back(recipe, read, source, writes=writes)


def write_held_out(
    recipe: ApplianceRecipe, held: HeldOut | None, run_dir: Path, *, processes: int | None = None
) -> tuple[ApplianceRecipe, str | None]:
    if held is not None and held.deferred:
        held = plan_held_out(recipe)
    writes = held is not None and held.write and held.rows is not None
    if writes:
        folder = Path(run_dir) / "data"
        data.write_split(
            held.rows,
            held.parts,
            folder,
            source=held.source,
            seed=recipe.run.seed,
            fractions=dict(held.fractions or {}),
            system_prompt=recipe.transform.system_prompt,
            group_by=query_group_by(recipe.transform.kind, held.rows.rows),
        )
        recipe = with_split(recipe, folder / "train.jsonl", processes=processes)
    else:
        recipe = counted(recipe, processes=processes)
    recipe = pre_flight(recipe, Path(run_dir), processes=processes, fresh=writes)
    flow.persist_run_recipe(Path(run_dir), recipe)
    return recipe, held.advisory if held is not None else None


def with_split(
    recipe: ApplianceRecipe, train: Path, *, processes: int | None = None
) -> ApplianceRecipe:
    t = recipe.transform.model_copy(update={"dataset": str(train)})
    return counted(recipe.model_copy(update={"transform": t}), processes=processes)


def counted(recipe: ApplianceRecipe, *, processes: int | None = None) -> ApplianceRecipe:
    budget = recipe.budget
    rows = Path(recipe.transform.dataset or "").expanduser()
    if recipe.transform.kind not in TRAINED or not (budget and budget.epochs and rows.is_file()):
        return recipe
    read = data.validate(rows)
    steps, _ = recipe.steps_over(len(read.rows), processes=processes, shape=read.shape)
    budget = budget.model_copy(update={"steps": steps})
    budget.model_fields_set.discard("steps")
    return recipe.model_copy(update={"budget": budget})


def with_handed_split(recipe: ApplianceRecipe) -> ApplianceRecipe:
    train = os.environ.get(SPLIT_ENV)
    return with_split(recipe, Path(train)) if train else counted(recipe)


def has_pre_flight(recipe: ApplianceRecipe) -> bool:
    section = recipe.pre_flight
    return section is not None and (section.check_env or section.filter_pass_rate is not None)


def pre_flight(
    recipe: ApplianceRecipe, run_dir: Path, *, processes: int | None = None, fresh: bool = False
) -> ApplianceRecipe:
    if not has_pre_flight(recipe):
        return recipe
    section = recipe.pre_flight
    target = run_dir / PRE_FLIGHT_FILE
    record: dict[str, Any] = {"schema": "actuator.pre-flight/v1"}
    parts = data.split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    source = parts["train"] if parts else None
    if source is not None and section.filter_pass_rate is not None and not fresh:
        earlier = flow.read_json(filter_record(source)) or {}
        unfiltered = source.parent / UNFILTERED_TRAIN
        if unfiltered.is_file() and earlier.get("kept_sha256") == sha256_file(source):
            source = unfiltered
    if section.check_env:
        spec = pre_flight_env_spec(recipe)
        if spec is None:
            raise flow.not_run("pre_flight.check_env requires an environment.")
        rows = list(data.iter_rows(source)) if source else None
        unseen = (
            list(data.iter_rows(parts["unseen"])) if parts and recipe.eval.mode != "none" else None
        )
        report = check_environment(spec, tasks=rows or None, train_rows=rows, eval_rows=unseen)
        record["env_check"] = {"environment": spec, **report.to_dict()}
        flow.write_json(target, record)
        if not report.passed:
            raise flow.FlowError(
                f"pre_flight.check_env ({spec}): {report.verdict}. Full report: {target}.",
                facts={"environment": spec, "verdict": report.verdict},
            )
    if section.filter_pass_rate is not None:
        if source is None:
            raise flow.not_run("pre_flight.filter_pass_rate needs a file in transform.dataset.")
        train, record["filter"] = _keep_solvable(recipe, parts, source, run_dir / "data")
        recipe = with_split(recipe, train, processes=processes)
        flow.write_json(target, record)
    return recipe


def pre_flight_env_spec(recipe: ApplianceRecipe) -> str | None:
    if recipe.transform.environment:
        return str(recipe.transform.environment)
    heads = (e.split("=", 1)[0].strip() for e in str(recipe.transform.reward or "").split(","))
    return next((h for h in heads if h.startswith(MANAGED_ENV_PREFIXES)), None)


def check_environment(spec: str, **options: Any) -> Any:
    from actuator.adapters.trl import openenv

    env = None
    try:
        env = load_environment(spec)
        return run_env_integrity_check(env, **options)
    except openenv.OpenEnvError as exc:
        raise flow.FlowError(f"Could not reach {spec}: {exc}. Nothing was checked.") from None
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            with contextlib.suppress(OSError, RuntimeError):
                close()


def _keep_solvable(
    recipe: ApplianceRecipe, parts: Mapping[str, Path], source: Path, folder: Path
) -> tuple[Path, dict[str, Any]]:
    section = recipe.pre_flight
    s = recipe.trainer_settings
    low, high = section.filter_pass_rate
    local = [
        e.strip()
        for e in str(recipe.transform.reward or "").split(",")
        if e.strip() and not e.strip().lower().startswith(("judge:", "rubric:"))
    ]
    wanted = {
        "model": recipe.model,
        "reward": ",".join(local) or None,
        "env": recipe.transform.environment,
        "samples": section.filter_samples,
        "min_pass": low,
        "max_pass": high,
        "max_new_tokens": s.max_length or FILTER_TOKENS,
        "enable_thinking": s.enable_thinking,
        "seed": recipe.run.seed,
    }
    if wanted["reward"] is None and wanted["env"] is None:
        raise flow.not_run("pre_flight.filter_pass_rate requires a local reward or environment.")
    train = folder / "train.jsonl"
    unfiltered = folder / UNFILTERED_TRAIN
    folder.mkdir(parents=True, exist_ok=True)
    given = parts["train"].parent
    if given.resolve() != folder.resolve():
        for path in (given / "split.json", *(p for n, p in parts.items() if n != "train")):
            shutil.copy2(path, folder / path.name)
        shutil.copy2(source, unfiltered)
        train.unlink(missing_ok=True)
    elif source.resolve() == train.resolve():
        train.replace(unfiltered)
    record = filter_record(train)
    came_from = {"source_sha256": sha256_file(unfiltered)}
    earlier = flow.read_json(record) or {}
    if train.is_file() and earlier.get("kept_sha256") == sha256_file(train):
        if all(earlier.get(k) == v for k, v in (wanted | came_from).items()):
            return train, {**earlier, "reused": True}
    train.unlink(missing_ok=True)
    record.unlink(missing_ok=True)
    req = {
        **wanted,
        "data": str(unfiltered),
        "out": str(train),
        "max_length": s.max_length,
        "quantization": recipe.quantization,
        "batch_size": recipe.eval.batch_size,
    }
    done = ask_module(
        "actuator.data.generate", req, doing="pre_flight.filter_pass_rate", shown=True
    )
    kept = {**done, **came_from, "kept_sha256": sha256_file(train)}
    flow.write_json(record, kept)
    return train, kept


def _outside_judges(spec: str | None, *, pairwise: bool = False) -> list[str]:
    if not spec:
        return []
    parse = (judge_llm if pairwise else reward_judge).parse_judge_spec
    entries = [spec] if pairwise else map(str.strip, spec.split(","))
    said = []
    for judge in (parse(e) for e in entries if pairwise or e.startswith("judge:")):
        url = urllib.parse.urlparse(str(judge.base_url))
        host = url.hostname or judge.base_url
        model = judge.model or (spec if pairwise else "")
        if url.scheme == "cli":
            said.append(f"{model or f'cli:{host}'} via local CLI subscription")
        elif url.scheme != "local" and host not in _LOOPBACK:
            said.append(f"{model} at {host}")
    return said


def _counts(recipe: ApplianceRecipe, held: HeldOut | None) -> dict[str, int] | None:
    counts = held.counts() if held is not None else None
    if counts:
        return counts
    parts = data.split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    return {k: sum(1 for _ in data.iter_rows(p)) for k, p in (parts or {}).items()} or None


def check_summary(recipe: ApplianceRecipe, held: HeldOut | None) -> list[str]:
    dataset = recipe.transform.dataset
    most = heldout_check.MAX_ROWS
    if recipe.eval.mode == "none":
        return ["No check: the recipe turns checks off (`eval.mode: none`)."]
    if recipe.transform.kind in flow.HEADS:
        return [
            "Judged: the training keeps some of the examples apart and checks the result on them."
        ]
    if dataset is None and held is None:
        where = (
            f"in {recipe.transform.environment}, which has"
            if recipe.transform.environment
            else "on built-in prompts, which have"
        )
        return [f"No held-back check: this run trains {where} no examples to hold back."]
    if held is not None and held.deferred:
        frac = recipe.eval.heldout_fraction
        share = "a tenth" if frac is None else f"{frac:.0%}"
        return [
            f"Judged: the run holds back {share} of the distinct examples in {dataset} "
            f"(at least {heldout_check.MIN_HELDOUT_ROWS}) and compares both models on up to {most} of them."
        ]
    advisory = [held.advisory] if held is not None and held.advisory else []
    counts = _counts(recipe, held)
    if not counts or not counts.get("unseen"):
        return advisory or (["No check."] if counts else [])
    unseen = counts["unseen"]
    of = f" of its {counts['rows']:,} examples" if "rows" in counts else ""
    aside = (
        f" ({counts['copies_set_aside']:,} repeated set aside)"
        if counts.get("copies_set_aside")
        else ""
    )
    on = "all" if unseen <= most else most
    if recipe.transform.kind in ("rerank", "embed") and dataset:
        found = heldout_check.unseen(dataset)
        if found is not None and found[0] in ("scored-pairs", "retrieval-pairs"):
            queries = heldout_check.grouped_query_count(found[1])
            if queries and queries < unseen:
                return [
                    f"Judged: the run holds back {unseen:,} rows across {queries:,} grouped "
                    f"queries{of}{aside} and compares both models on all {queries:,} queries.",
                    *advisory,
                ]
    return [
        f"Judged: the run holds back {unseen:,}{of}{aside} and compares both models on {on} of them.",
        *advisory,
    ]


def pre_flight_notes(recipe: ApplianceRecipe, held: HeldOut | None = None) -> list[str]:
    section = recipe.pre_flight
    if section is None:
        return []
    said = []
    if section.check_env:
        said.append(
            f"Before training, {pre_flight_env_spec(recipe)} is checked; a broken or gameable one stops the run."
        )
    if section.filter_pass_rate is not None:
        low, high = section.filter_pass_rate
        prompts = (_counts(recipe, held) or {}).get("train")
        cost = f" (about {prompts * section.filter_samples:,} answers)" if prompts else ""
        said.append(
            f"First, {recipe.model} answers each training prompt {section.filter_samples} times{cost}; "
            f"those it solves {low:g} to {high:g} of the time are kept."
        )
    return said


def outside_calls(
    recipe: ApplianceRecipe, held: HeldOut | None, *, judged: int | None = None
) -> list[str]:
    said = []
    counts = _counts(recipe, held) or {}
    rewards = ", ".join(_outside_judges(recipe.transform.reward))
    if rewards and recipe.transform.kind in ("grpo", "sdpo"):
        s = recipe.trainer_settings
        batch = int(s.per_device_train_batch_size or 1) * int(s.gradient_accumulation_steps or 1)
        steps = recipe.budget.steps if recipe.budget is not None else None
        if steps is None and recipe.budget and "train" in counts:
            steps, _ = recipe.steps_over(counts["train"], processes=1)
        often = f", about {steps * batch:,} times" if steps else ""
        said.append(f"Training calls {rewards} once for each answer the model writes{often}.")
    if recipe.eval.mode == "none":
        return said
    up_to = held is not None and held.deferred
    if judged is None:
        judged = (
            heldout_check.MAX_ROWS
            if up_to
            else min(counts.get("unseen", 0), heldout_check.MAX_ROWS)
        )
    if rewards and judged:
        said.append(
            f"Judging calls {rewards} {'up to' if up_to else 'about'} {2 * judged * recipe.eval.samples:,} times."
        )
    pairwise = ", ".join(_outside_judges(comparing_judge(recipe), pairwise=True))
    if pairwise:
        cap = recipe.eval.generation_samples
        rows = "each held-back example" if cap is None else f"each of {cap} held-back examples"
        said.append(f"The judge calls {pairwise} twice for {rows}, once in each order.")
    return said
