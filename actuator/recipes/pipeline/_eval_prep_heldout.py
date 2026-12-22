"""Held-out dataset splitting, outside-judge accounting, and check summary formatting."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.data.rows import split_parts
from actuator.errors import ActuatorRefusal
from actuator.eval import heldout as heldout_check
from actuator.eval.spec import HELDOUT
from actuator.recipes.pipeline._eval_prep_preflight import pre_flight, with_split
from actuator.recipes.pipeline.types import (
    SELECT_BEST_ROWS,
    FlowError,
    _engine,
    local_dataset_path,
)
from actuator.recipes.schema import ApplianceRecipe

UNPLANNED = object()
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_NO_REWARD = (
    "the check scores the model's answers to its prompts with the recipe's reward, and the "
    "examples are prompts without answers and the recipe names no reward"
)


def asked_check(recipe: ApplianceRecipe) -> str | None:
    if recipe.eval_mode == "none":
        return None
    if HELDOUT in recipe.probes:
        return "The held-out check the recipe declares (preserve: heldout)"
    if recipe.eval is not None and recipe.eval.heldout_fraction is not None:
        return (
            "The recipe's check on held-back examples (eval.heldout_fraction: "
            f"{recipe.eval.heldout_fraction:g})"
        )
    if recipe.judge:
        return f"The judge the recipe names ({recipe.judge})"
    return None


@dataclass(frozen=True)
class HeldOut:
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
        counts = {name: len(indices) for name, indices in self.parts.items()}
        kept = len({i for indices in self.parts.values() for i in indices})
        return {
            **counts,
            "rows": len(self.rows.rows),
            "copies_set_aside": len(self.rows.rows) - kept,
        }


def _effective_reward(recipe: ApplianceRecipe) -> str | None:
    env_spec = recipe.transform.environment
    reward_spec = recipe.transform.reward
    if env_spec and str(env_spec).strip().lower().startswith("env:"):
        env_part = str(env_spec).strip()
        if not reward_spec:
            return env_part
        entries = [e.strip() for e in str(reward_spec).split(",") if e.strip()]
        if any(e == env_part or e.startswith((f"{env_part}:", f"{env_part}=")) for e in entries):
            return str(reward_spec)
        return f"{env_part},{reward_spec}"
    return reward_spec


def _builtin_env_is_splittable(recipe: ApplianceRecipe) -> bool:
    env_spec = str(recipe.transform.environment or "").strip()
    if not env_spec.lower().startswith("env:"):
        return False
    try:
        from actuator.probes.envs import load_environment

        env = load_environment(env_spec)
    except (ActuatorRefusal, ImportError, KeyError, ValueError):
        return False
    return (not getattr(env, "multi_turn", False)) and len(
        env.dataset_rows()
    ) >= heldout_check.MIN_HELDOUT_ROWS * 2


def _plan_builtin_env_heldout(recipe: ApplianceRecipe) -> HeldOut | None:
    from actuator.data.cli import SPLIT_DEFAULTS
    from actuator.data.rows import DataRefusal, Validated, distinct_examples, with_system_prompt
    from actuator.data.rows import split as split_rows

    env_spec = str(recipe.transform.environment or "").strip()
    if not env_spec.lower().startswith("env:") or recipe.eval_mode == "none":
        return None
    try:
        from actuator.probes.envs import load_environment

        env = load_environment(env_spec)
    except (ActuatorRefusal, ImportError, KeyError, ValueError):
        return None
    if getattr(env, "multi_turn", False):
        return None
    raw_rows = [dict(r) for r in env.dataset_rows()]
    if not raw_rows:
        return None
    digest = hashlib.sha256(
        json.dumps(raw_rows, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    read = Validated(path=Path(env_spec), sha256=digest, shape="prompt-only", rows=raw_rows)
    if recipe.transform.system_prompt:
        read = with_system_prompt(read, recipe.transform.system_prompt)
    distinct = distinct_examples(read.rows, read.shape)
    declared = recipe.eval.heldout_fraction if recipe.eval is not None else None
    held_n = heldout_check.held_back(distinct, declared)
    floor_note = (
        (
            f"eval.heldout_fraction ({declared:g}) is {round(distinct * declared)} of {distinct:,} "
            f"distinct tasks, below the {heldout_check.MIN_HELDOUT_ROWS} a verdict needs, so {held_n} are held back."
        )
        if (declared is not None and held_n and held_n > round(distinct * declared))
        else None
    )
    if held_n == 0 and declared is None and distinct >= heldout_check.MIN_HELDOUT_ROWS * 2:
        held_n = heldout_check.MIN_HELDOUT_ROWS
    if held_n <= 0 or held_n >= distinct:
        return None
    if bool(recipe.trainer_settings.select_best) and distinct >= SELECT_BEST_ROWS:
        dev = SPLIT_DEFAULTS["dev"]
        unseen = held_n / distinct
        most = (distinct - round(distinct * dev) - 1) / distinct
        if dev + unseen >= 1.0 or unseen > most:
            unseen = most if most > 0 else SPLIT_DEFAULTS["unseen"]
        fractions = {"dev": dev, "unseen": unseen}
    else:
        fractions = {"dev": 0.0, "unseen": held_n / distinct}
    try:
        cut = split_rows(
            read.rows,
            shape=read.shape,
            seed=recipe.run.seed,
            dev=fractions["dev"],
            unseen=fractions["unseen"],
        )
    except DataRefusal:
        return None
    return HeldOut(source=env_spec, rows=read, parts=cut, fractions=fractions, advisory=floor_note)


def _refuse_unsupported_row_ctk(
    recipe: ApplianceRecipe, rows_seq: Sequence[Mapping[str, Any]]
) -> None:
    from actuator.data.rows import (
        DataRefusal,
        clean_chat_template_kwargs,
        supports_per_row_chat_template_kwargs,
    )

    if supports_per_row_chat_template_kwargs(
        recipe.transform.kind,
        engine=_engine(recipe),
        distill_on_policy=bool(recipe.trainer_settings.distill_on_policy),
    ):
        return
    if any(
        clean_chat_template_kwargs(r.get("chat_template_kwargs"))
        for r in rows_seq
        if isinstance(r, Mapping) and "chat_template_kwargs" in r
    ):
        raise DataRefusal(
            (
                "Per-row chat_template_kwargs are not consumed during training by "
                f"{recipe.transform.kind!r} on engine {_engine(recipe)!r}, so training and "
                "held-out evaluation would disagree. Remove chat_template_kwargs or set "
                "uniform training.enable_thinking."
            ),
            code="unsupported_chat_template_kwargs",
        )


def _cut_heldout_indices(
    recipe: ApplianceRecipe, read: Any, dataset: str, *, select_best: bool
) -> tuple[dict[str, list[int]] | None, dict[str, float], str | None, str | None]:
    from actuator.data.cli import SPLIT_DEFAULTS
    from actuator.data.rows import DataRefusal, distinct_examples
    from actuator.data.rows import split as split_rows

    total = len(read.rows)
    kind = recipe.transform.kind
    declared = recipe.eval.heldout_fraction if recipe.eval is not None else None
    distinct = distinct_examples(read.rows, read.shape)
    held = heldout_check.held_back(distinct, declared)
    floor_note = (
        (
            f"eval.heldout_fraction ({declared:g}) is {round(distinct * declared)} of your {distinct:,} distinct examples, "
            f"below the {heldout_check.MIN_HELDOUT_ROWS} a verdict needs, so {held} are held back."
        )
        if (declared is not None and held and held > round(distinct * declared))
        else None
    )
    fractions = {"dev": 0.0, "unseen": 0.0}
    if select_best:
        if distinct < SELECT_BEST_ROWS:
            raise FlowError(
                (
                    "training.select_best keeps the checkpoint scoring best on development "
                    f"rows, and transform.dataset ({dataset}) has {distinct} distinct, too "
                    f"few (need >= {SELECT_BEST_ROWS}). Nothing was run."
                )
            )
        dev = SPLIT_DEFAULTS["dev"]
        unseen = held / distinct if held else (declared or SPLIT_DEFAULTS["unseen"])
        most = (distinct - round(distinct * dev) - 1) / distinct
        if dev + unseen >= 1.0 or unseen > most:
            unseen = most if most > 0 else SPLIT_DEFAULTS["unseen"]
        fractions = {
            "dev": dev,
            "unseen": max(unseen, 1.0 / distinct) if round(distinct * unseen) < 1 else unseen,
        }
    elif held:
        fractions = {"dev": 0.0, "unseen": held / distinct}
    elif declared is not None:
        fractions = {"dev": 0.0, "unseen": declared}
    else:
        copies = f" ({distinct} distinct)" if distinct < total else ""
        return (
            None,
            fractions,
            (
                f"{dataset} has {total} examples{copies}, and holding some back for a verdict "
                f"takes at least {heldout_check.MIN_SPLIT_ROWS} distinct ones"
            ),
            floor_note,
        )
    embed_group = (
        "query"
        if (
            kind in ("embed", "rerank")
            and read.rows
            and all(isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in read.rows)
        )
        else None
    )
    unseen_frac = fractions["unseen"]
    if embed_group is not None:
        n_groups = len({str(r["query"]).strip() for r in read.rows})
        if n_groups >= 10 and round(n_groups * unseen_frac) < heldout_check.MIN_HELDOUT_ROWS:
            unseen_frac = min(0.3, heldout_check.MIN_HELDOUT_ROWS / n_groups)
    try:
        cut = split_rows(
            read.rows,
            shape=read.shape,
            seed=recipe.run.seed,
            dev=fractions["dev"],
            unseen=unseen_frac,
            group_by=embed_group,
        )
        return cut, fractions, None, floor_note
    except DataRefusal:
        why = (
            (
                f"its {total} examples hold {distinct} distinct ones, too few to hold some "
                "back and train on the rest"
            )
            if distinct < total
            else f"its {total} examples are too few to hold some back and train on the rest"
        )
        return None, fractions, why, floor_note


def plan_held_out(recipe: ApplianceRecipe, *, read_hub: bool = True) -> HeldOut | None:
    """Plan what this run holds back from its data without writing to disk."""
    from actuator.data.rows import DataRefusal, hub_validated, prompted, with_system_prompt
    from actuator.data.rows import validate as validate_rows

    if recipe.transform.kind in ("mopd", "decision", "router", "cartridge", "reward_head"):
        return None
    dataset = recipe.transform.dataset
    if dataset is None:
        return _plan_builtin_env_heldout(recipe)
    asked = asked_check(recipe)
    settings = recipe.trainer_settings
    select_best = bool(settings.select_best)
    parts = split_parts(dataset)
    if parts is not None:
        try:
            _refuse_unsupported_row_ctk(
                recipe, validate_rows(Path(parts["train"]), prefer=recipe.transform.kind).rows
            )
        except DataRefusal as exc:
            if exc.code in ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs"):
                raise
        _refuse_unframed_split(recipe, Path(parts["train"]))
        if asked is not None and not parts["unseen"].read_text(encoding="utf-8").strip():
            raise FlowError(
                (
                    f"{asked} judges the trained model on examples held back from its data, "
                    f"and the split it names ({dataset}) holds none back. Nothing was run."
                )
            )
        return None
    if select_best and recipe.eval_mode == "none":
        raise FlowError(
            (
                "training.select_best keeps the checkpoint scoring best on development rows, "
                "and eval_mode: none holds none back. Switch one off. Nothing was run."
            )
        )
    checks = recipe.eval_mode != "none"
    pre = recipe.pre_flight
    writes = (
        _engine(recipe) == "mlx"
        or bool(recipe.transform.system_prompt)
        or (pre is not None and (pre.check_env or pre.filter_pass_rate is not None))
    )
    local = local_dataset_path(dataset)
    if not checks and not writes:
        if local is not None and local.is_file():
            try:
                read = validate_rows(local, prefer=recipe.transform.kind)
                _refuse_unsupported_row_ctk(recipe, read.rows)
                return HeldOut(
                    source=str(local.resolve()),
                    rows=read,
                    parts={"train": list(range(len(read.rows))), "unseen": []},
                    fractions={"dev": 0.0, "unseen": 0.0},
                    write=False,
                )
            except DataRefusal as exc:
                if exc.code in ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs"):
                    raise
        return None
    if local is not None and not local.is_file():
        raise FlowError(
            (
                f"transform.dataset: {local} is a folder, not a file of examples. Name the "
                "file. Nothing was run."
            )
        )
    source = str(local.resolve()) if local is not None else str(dataset)
    if local is None and not read_hub:
        return HeldOut(source=source, deferred=True)
    kind = recipe.transform.kind
    try:
        read = (
            validate_rows(local, prefer=kind)
            if local is not None
            else hub_validated(dataset, prefer=kind)
        )
        _refuse_unsupported_row_ctk(recipe, read.rows)
        if kind == "distill" and bool(settings.distill_on_policy):
            read = prompted(read)
        if recipe.transform.system_prompt:
            read = with_system_prompt(read, recipe.transform.system_prompt)
    except DataRefusal as exc:
        if exc.code in ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs"):
            raise
        reason = str(exc).rstrip(".")
        if asked is not None:
            raise FlowError(
                (
                    f"{asked} judges on held-back examples, and {dataset} could not be read: "
                    f"{reason}. Nothing was run."
                )
            ) from None
        if writes or select_best:
            raise FlowError(f"transform.dataset: {reason}. Nothing was run.") from None
        return HeldOut(
            source=source,
            advisory=(
                f"The examples could not be read to hold some back ({reason}), so this run "
                "trains on them as they are and makes no check."
            ),
        )
    total = len(read.rows)
    why = _unjudged(recipe, read.shape, asked) if checks else None
    cut = None
    fractions = {"dev": 0.0, "unseen": 0.0}
    floor_note = None
    if checks and why is None:
        cut, fractions, why, floor_note = _cut_heldout_indices(
            recipe, read, dataset, select_best=select_best
        )
    if why is not None:
        if asked is not None or select_best:
            what = asked or "training.select_best (development rows to choose the best checkpoint)"
            rem = (
                (
                    "Name a reward (transform.reward), give examples with answers, or remove "
                    "that check."
                )
                if why == _NO_REWARD
                else "Add examples, or remove that check to train on all of them without one."
            )
            raise FlowError(
                f"{what} needs examples held back from the data, and {why}. {rem} Nothing was run."
            )
        adv = (
            f"No check: {why}, so this run trains on all of its examples and cannot say "
            "whether the model improved."
        )
        return HeldOut(
            source=source,
            rows=read if writes else None,
            parts={"train": list(range(total)), "unseen": []} if writes else None,
            fractions={"dev": 0.0, "unseen": 0.0} if writes else None,
            advisory=adv,
        )
    return HeldOut(
        source=source,
        rows=read,
        parts=cut or {"train": list(range(total)), "unseen": []},
        fractions=fractions,
        advisory=floor_note,
    )


def _unjudged(recipe: ApplianceRecipe, shape: str, asked: str | None) -> str | None:
    if shape in ("decision", "router-traces") or recipe.transform.kind in (
        "decision",
        "router",
        "cartridge",
        "reward_head",
    ):
        return None
    metric = (
        heldout_check.PAIRWISE
        if recipe.transform.kind == "reward"
        else heldout_check.METRICS[shape]
    )
    if metric != "reward" or recipe.transform.environment:
        return None
    if recipe.transform.reward is None:
        return _NO_REWARD
    outside = _outside_judges(recipe.transform.reward)
    if outside and asked is None:
        return (
            f"the check would score the model's answers with {', '.join(outside)}, a service "
            "outside this computer that is paid by the call, and nothing in the recipe asks "
            "for a judged check"
        )
    return None


def _outside_judges(spec: str | None, *, pairwise: bool = False) -> list[str]:
    if not spec:
        return []
    found: list[tuple[str, str]] = []
    if pairwise:
        from actuator.eval.judge_llm import parse_judge_spec as pairwise_spec

        cfg = pairwise_spec(spec)
        found.append((cfg.model or spec, cfg.base_url))
    else:
        from actuator.probes.judge import parse_judge_spec

        for entry in (e.strip() for e in spec.split(",") if e.strip()):
            if entry.startswith("judge:group:"):
                from actuator.probes.group_judge import parse_group_judge_spec

                cfg = parse_group_judge_spec(entry)
                found.append((cfg.model, cfg.base_url))
            elif entry.startswith("judge:"):
                cfg = parse_judge_spec(entry)
                found.append((cfg.model, cfg.base_url))
    out: list[str] = []
    for model, url in found:
        if str(url).startswith("cli://"):
            cli_name = str(url).removeprefix("cli://")
            out.append(
                (
                    f"{model if (model and model != f'cli:{cli_name}') else f'cli:{cli_name}'}"
                    " via local CLI subscription"
                )
            )
        else:
            host = urllib.parse.urlparse(url).hostname or url
            if host not in _LOOPBACK:
                out.append(f"{model} at {host}")
    return out


def check_summary(recipe: ApplianceRecipe, held: HeldOut | None) -> list[str]:
    dataset = recipe.transform.dataset
    if recipe.eval_mode == "none":
        return ["No check: the recipe turns checks off (eval_mode: none)."]
    if dataset is None and held is None:
        return [
            (
                f"No check: this run trains in {recipe.transform.environment}, which holds no "
                "examples of its own to hold back."
            )
        ]
    if held is not None and held.deferred:
        dec = recipe.eval.heldout_fraction if recipe.eval is not None else None
        share = (
            f"{dec:.0%} of its distinct examples (at least {heldout_check.MIN_HELDOUT_ROWS})"
            if dec is not None
            else (
                f"a tenth of its distinct examples (from {heldout_check.MIN_HELDOUT_ROWS} to "
                f"{heldout_check.MAX_ROWS})"
            )
        )
        return [
            (
                f"Judged: as it starts, the run reads {dataset} and holds back {share}, then "
                "judges the trained model against the original on up to "
                f"{heldout_check.MAX_ROWS} of them; data that cannot give that check is "
                "refused then, before training."
            )
        ]
    counts = held.counts() if held is not None else None
    if counts is None:
        parts = split_parts(dataset)
        if parts is None:
            return [held.advisory] if (held is not None and held.advisory) else []
        from actuator.data.jsonl import iter_jsonl_lines

        unseen = sum(1 for _ in iter_jsonl_lines(parts["unseen"].read_text(encoding="utf-8")))
        total = None
    else:
        unseen = counts.get("unseen", 0)
        total = counts["rows"]
    if not unseen:
        return [held.advisory] if (held is not None and held.advisory) else ["No check."]
    judged = min(unseen, heldout_check.MAX_ROWS)
    of = f" of its {total:,} examples" if total is not None else ""
    copies = counts.get("copies_set_aside", 0) if counts is not None else 0
    aside = (
        (
            f" ({copies:,} repeated example{'s' if copies != 1 else ''} set aside, so each is "
            "judged once)"
        )
        if copies
        else ""
    )
    on = "all of them" if judged == unseen else f"{judged} of them"
    lines = [
        (
            f"Judged: the run holds back {unseen:,}{of}{aside} and judges the trained model "
            f"against the original on {on}."
        )
    ]
    if held is not None and held.advisory:
        lines.append(held.advisory)
    return lines


def outside_calls(
    recipe: ApplianceRecipe, held: HeldOut | None, *, judged: int | None = None
) -> list[str]:
    said: list[str] = []
    s = recipe.trainer_settings
    rewards = _outside_judges(recipe.transform.reward)
    if rewards and recipe.transform.kind in (
        "grpo",
        "sdpo",
    ):
        per_step = int(s.per_device_train_batch_size or 1) * int(s.gradient_accumulation_steps or 1)
        steps = recipe.budget.steps if recipe.budget is not None else None
        if steps is None and held is not None and held.parts is not None and recipe.budget:
            from actuator.recipes.schema import steps_for_epochs

            steps, _ = steps_for_epochs(
                len(held.parts["train"]),
                int(recipe.budget.epochs or 1),
                kind=recipe.transform.kind,
                batch=int(s.per_device_train_batch_size or 1),
                accumulation=int(s.gradient_accumulation_steps or 1),
                trainer_args=recipe.trainer_args,
            )
        how = (
            (
                f"about {steps * per_step:,} times (one call for each answer the model "
                f"writes, {per_step} a step for {steps:,} steps)"
            )
            if steps
            else "once for each answer the model writes"
        )
        said.append(f"Training calls {', '.join(rewards)} to score answers, {how}.")
    if getattr(recipe, "eval_mode", None) == "none":
        return said
    counts = held.counts() if held is not None else None
    up_to = held is not None and held.deferred
    if counts is not None:
        unseen = counts.get("unseen", 0)
    elif up_to:
        unseen = heldout_check.MAX_ROWS
    else:
        parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
        from actuator.data.jsonl import iter_jsonl_lines

        unseen = (
            0
            if parts is None
            else sum(1 for _ in iter_jsonl_lines(parts["unseen"].read_text(encoding="utf-8")))
        )
    judged = min(unseen, heldout_check.MAX_ROWS) if judged is None else judged
    if rewards and judged:
        samples = recipe.evaluation.samples if recipe.evaluation is not None else 1
        about = "up to" if up_to else "about"
        said.append(
            (
                f"Judging the result calls {', '.join(rewards)} {about} "
                f"{2 * judged * samples:,} times (each of {about} {judged} held-back prompts, "
                f"{samples} answer(s) each, for the original model and for yours)."
            )
        )
    if recipe.judge:
        pairwise = _outside_judges(recipe.judge, pairwise=True)
        if pairwise:
            cap = (
                recipe.eval.generation_samples
                if (recipe.eval is not None and recipe.eval.generation_samples is not None)
                else None
            )
            said.append(
                (
                    f"The judge calls {', '.join(pairwise)} about {2 * cap} times (each of {cap} "
                    "held-back examples, both answers shown in both orders)."
                )
                if cap is not None
                else (
                    f"The judge calls {', '.join(pairwise)} twice per held-back example (both "
                    "answers shown in both orders across the full held-out set)."
                )
            )
    return said


def _refuse_unframed_split(recipe: ApplianceRecipe, train: Path) -> None:
    wanted = recipe.transform.system_prompt
    if not wanted:
        return
    try:
        record = json.loads((train.parent / "split.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    written = record.get("system_prompt") if isinstance(record, dict) else None
    if written != wanted:
        how = "with another system prompt" if written else "without a system prompt"
        raise FlowError(
            (
                f"transform.system_prompt is set, and the split this recipe names ({train}) "
                f"was written {how}. Name the unsplit data or remove transform.system_prompt. "
                "Nothing was run."
            )
        )


def write_held_out(
    recipe: ApplianceRecipe, held: HeldOut | None, run_dir: Path, *, processes: int | None = None
) -> tuple[ApplianceRecipe, str | None]:
    if held is not None and held.deferred:
        held = plan_held_out(recipe)
    if held is None:
        return pre_flight(recipe, run_dir, processes=processes), None
    if not held.write or held.rows is None:
        return pre_flight(recipe, run_dir, processes=processes), held.advisory
    from actuator.data.rows import write_split

    folder = Path(run_dir) / "data"
    embed_group = (
        "query"
        if (
            recipe.transform.kind in ("embed", "rerank")
            and held.rows.rows
            and all(
                isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in held.rows.rows
            )
        )
        else None
    )
    write_split(
        held.rows,
        held.parts,
        folder,
        source=held.source,
        seed=recipe.run.seed,
        fractions=dict(held.fractions or {}),
        system_prompt=recipe.transform.system_prompt,
        group_by=embed_group,
    )
    return pre_flight(
        with_split(recipe, folder / "train.jsonl", processes=processes),
        run_dir,
        processes=processes,
        fresh=True,
    ), held.advisory
