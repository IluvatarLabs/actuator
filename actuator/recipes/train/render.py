"""Recipe YAML rendering, settings extraction, epoch compilation, and data comments."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import Validated, hub_parts
from actuator.errors import ActuatorRefusal
from actuator.recipes import named
from actuator.recipes.schema import steps_for_epochs
from actuator.recipes.train.constants import (
    _CIRCUIT_BREAKER_STEPS,
    _CIRCUIT_BREAKER_STEPS_WHY,
    _TASK_SET_STEPS,
    _TASK_SET_STEPS_WHY,
    _TRL_PASSES,
    _TRL_PASSES_WHY,
    DEFAULT_EVAL,
    Note,
)

_KEY = re.compile(r"[A-Za-z_][\w.]*")


def settings(document: Mapping[str, Any], lines: Sequence[str]) -> list[dict[str, Any]]:
    """Extract ``[{"key", "value", "why"}]`` from a compiled recipe and its comment lines."""
    flat: dict[str, Any] = {}
    for top, value in document.items():
        flat[top] = value
        if isinstance(value, Mapping):
            flat.update({f"{top}.{key}": item for key, item in value.items()})
    reasons: dict[str, tuple[str, bool]] = {}
    for line in lines:
        keys = []
        at = 0
        while (found := _KEY.match(line, at)) and found.group() in flat:
            key = found.group()
            given = f"{key}={flat[key]}"
            if not line.startswith(given, at):
                break
            keys.append(key)
            at += len(given)
            if not line.startswith(", ", at):
                break
            at += 2
        if keys and line.startswith(": ", at):
            reasons.update(dict.fromkeys(keys, (line[at + 2 :], True)))
        else:
            found = _KEY.match(line)
            if found and found.group() in flat:
                key = found.group()
                if line.startswith(f"{key}: ") and not reasons.get(key, ("", False))[1]:
                    reasons[key] = (line[len(key) + 2 :], False)
    listed: list[str] = []
    for top, value in document.items():
        listed += (
            [top]
            if (top in reasons or not isinstance(value, Mapping))
            else [f"{top}.{k}" for k in value]
        )
    return [{"key": k, "value": flat[k], "why": reasons.get(k, (None, False))[0]} for k in listed]


def render_recipe(
    document: dict[str, Any],
    lines: list[str],
    *,
    path: Path,
    written: bool = True,
    split: bool = False,
) -> str:
    """Render a compiled recipe document to commented YAML."""
    preserve_list = document.get("preserve") or []
    gate = str(preserve_list[0].get("probe", "")) if preserve_list else ""
    check = (
        "the unseen part held back as the test"
        if gate == DEFAULT_EVAL
        else (
            f"its training rows checked against {gate}'s test items (a pack's prompts; an "
            "lm-eval task's text it declares for decontamination, else its prompt), an item "
            "more than half covered by runs of 8 words from one training prompt stopping the "
            "run (Tulu 3's check)"
        )
    )
    dry = (
        (
            f"the data was split into {path.parent / 'data'}, {check}, and nothing else was "
            "written or trained. Saved to a file, this recipe trains on that split with "
            "`actuator run <the file>`; `actuator train` again needs another --out, since "
            f"{path.parent} now holds the split"
        )
        if split
        else (
            "nothing was written or trained. Without --dry-run, this recipe is written to "
            f"{path} and run"
        )
    )
    intro = (
        (
            f"Written by `actuator train`. `actuator run {path} --out <a new directory>` runs "
            "exactly this recipe again."
        )
        if written
        else f"A dry run of `actuator train`: {dry}."
    )
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    head = [
        *textwrap.wrap(intro, 88, initial_indent="# ", subsequent_indent="# ", **wrap),
        "#",
        "# Every value train chose or you typed, and why. Each is an ordinary recipe key: edit",
        "# it, or delete a toggle's line to switch it off, and run this file again.",
    ]
    for line in lines:
        head += textwrap.wrap(line, 88, initial_indent="#   ", subsequent_indent="#     ", **wrap)
    return "\n".join(head) + "\n\n" + yaml.safe_dump(document, sort_keys=False)


def _compile_epochs(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    kind: str,
    rows: Validated,
    train_rows: int,
    gpus: int,
) -> None:
    budget = document["budget"]
    training = document.get("training", {})
    name = composed.get(named.EPOCHS, (None, None))[1]
    if (
        rows.shape == "tasks"
        and "epochs" in budget
        and (train_rows == 0 or (named.EPOCHS not in typed and name == named.DEFAULT))
    ):
        budget.pop("epochs")
        budget["steps"] = _TASK_SET_STEPS
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(f"budget.steps={_TASK_SET_STEPS}: {_TASK_SET_STEPS_WHY}")
    if kind == "circuit_breaker" and "epochs" in budget and train_rows == 0:
        budget.pop("epochs")
        budget["steps"] = _CIRCUIT_BREAKER_STEPS
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(f"budget.steps={_CIRCUIT_BREAKER_STEPS}: {_CIRCUIT_BREAKER_STEPS_WHY}")
    if "epochs" in budget:
        epochs = budget.pop("epochs")
        try:
            steps, arithmetic = steps_for_epochs(
                train_rows,
                epochs,
                kind=kind,
                batch=training.get("per_device_train_batch_size", 1),
                accumulation=training.get("gradient_accumulation_steps", 1),
                processes=gpus,
                shape=rows.shape,
                trainer_args=document.get("trainer_args"),
            )
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"{exc} Nothing was written.", code=exc.code, facts=exc.facts, remedies=exc.remedies
            ) from None
        budget["steps"] = steps
        source = (
            f"--epochs {epochs}"
            if named.EPOCHS in typed
            else f"named recipe {name}, {_TRL_PASSES_WHY.format(kind=kind.upper())}"
            if (name == named.DEFAULT and kind in _TRL_PASSES)
            else f"named recipe {name}"
        )
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(f"budget.steps={steps}: {source}, compiled to a fixed count: {arithmetic}")
    warmup = "training.warmup_ratio"
    if budget.get("steps") == 1 and training.get("warmup_ratio") and warmup not in typed:
        training["warmup_ratio"] = 0.0
        comments[:] = [c for c in comments if not c.startswith(f"{warmup}=")]
        comments.append(
            f"{warmup}=0.0: the run is one step, and a warmup over ceil(ratio × 1) = 1 step would "
            "train it at a learning rate of 0 (transformers' get_warmup_steps and linear "
            "schedule); more examples, or --epochs, give it more steps"
        )


def _refuse_overlap(
    record: dict[str, Any], split_: tuple, sources: list[Validated], names: list[str], spec: str
) -> None:
    parts = split_[1]
    starts = [sum(len(s.rows) for s in sources[:n]) for n in range(len(sources))]

    def row(i: int) -> str:
        if len(sources) == 1:
            return str(i + 1)
        n = max(n for n, start in enumerate(starts) if start <= i)
        return f"{i - starts[n] + 1} of {names[n]}"

    for check in record["contamination"].values():
        if check["status"] == "overlap":
            found = ", ".join(row(parts["train"][i]) for i in check["overlapping_rows"]) + (
                " of your data" if len(sources) == 1 else ""
            )
            shown = "; ".join(
                f"test question {m['item'] + 1} ({m['prompt'][:60]!r}), {m['score']:.0%} covered"
                for m in check["matches"][:10]
            )
            more = len(check["matches"]) - 10
            if more > 0:
                shown += f"; and {more} more test questions"
            raise ActuatorRefusal(
                f"Some of your training examples repeat questions from the test your model is judged on ({spec}): "
                f"rows {found} hold more than half of a test question's words in runs of 8 words, Tulu 3's line "
                f"for a copied question ({shown}), so a score on that test could be remembered rather than learned. "
                "Remove those rows, or judge with another test (--eval heldout, your own unseen rows, is the default). Nothing was trained."
            )
        if check["status"] != "clean":
            raise ActuatorRefusal(
                f"Your training examples could not be checked against the test your model is judged on ({spec}): "
                f"{check['reason']}. Judge with another test (--eval heldout, your own unseen rows), or fix what the reason names. Nothing was trained."
            )


def _data_comments(
    ctx: Any, split_: tuple, warned: list[Note], *, tasks: str | None = None
) -> list[str]:
    described = []
    notes = []
    for spec, local, rows in zip(ctx.data, ctx.locals_, ctx.sources, strict=True):
        if tasks is not None:
            described.append(f"the container task set {tasks}")
        elif local is not None:
            described.append(f"{local.resolve()} ({rows.sha256})")
        else:
            repo, config, part, revision = hub_parts(spec)
            described.append(
                (
                    f"the Hugging Face Hub dataset {repo}'s {part} split"
                    f"{f' (configuration {config})' if config else ''} ({rows.sha256} of its "
                    "rows)"
                )
            )
            if revision is None:
                notes.append(
                    (
                        f"NOTE --data {spec} is not pinned: it reads whatever the Hub's main "
                        f"is on the day, so this run may not reproduce; pin it as {spec}"
                        "@<revision>"
                    )
                )
                warned.append(
                    (
                        (
                            f"{spec} is not pinned to a revision, so a later run may read "
                            f"different rows: give it as {spec}@<revision>"
                        ),
                        (
                            f"The dataset {repo} is read as it is on Hugging Face today, so a "
                            "later run may read different examples."
                        ),
                    )
                )
            if not rows.revision_verified:
                notes.append(
                    (
                        f"NOTE --data {spec}: the Hugging Face Hub could not be asked, or the "
                        "datasets library is in offline mode, so the copy of this dataset "
                        "already on this computer was read, and it may not be revision "
                        f"{revision}; split.json records revision_verified: false"
                    )
                )
    mixed, parts, mixing, _ = split_
    typed_cols = getattr(ctx.args, "columns", None)
    renamed = f", read through --columns {typed_cols}" if typed_cols else ""
    unseen = len(parts.get("unseen") or ())
    held = (
        "100% of rows (no held-out split)"
        if ctx.skip_split
        else (
            f"{unseen} unseen and {len(parts['dev'])} dev held out"
            if "dev" in parts
            else f"{unseen} unseen held out"
        )
    )
    check = (
        "dry run: no files written to disk"
        if ctx.dry_run
        else (
            "unseen rows held back as the held-out test"
            if ctx.eval_spec == DEFAULT_EVAL
            else f"training rows checked for overlap against {ctx.eval_spec}"
        )
    )
    if mixing is None:
        what = (
            f"the training split of {described[0]}{renamed}: "
            f"{f'{len(mixed.rows)} tasks' if tasks else f'{len(mixed.rows)} {mixed.shape} rows'}"
        )
    else:
        how = (
            "drawn by the weights "
            + ", ".join(f"{e['weight']:g}" for e in mixing["sources"])
            + (
                " (--mix-weights; datasets' interleave_datasets, stopping when one runs out, "
                "as LLaMA-Factory's interleave_probs does)"
            )
            if mixing["strategy"] != "concat"
            else "one after another (no --mix-weights; LLaMA-Factory's concat)"
        )
        counts = ", ".join(
            f"{e['mixed']} of {e['train']} training rows from {name}"
            for name, e in zip(ctx.data, mixing["sources"], strict=True)
        )
        what = (
            f"one mixed training split of {' and '.join(described)}{renamed}: each split on "
            f"its own, then the training rows mixed {how}: {counts}; split.json records the "
            "mix"
        )
    out = [
        (
            f"transform.dataset: {what}, which the data step (seed {SPLIT_DEFAULTS['seed']}, "
            f"{held}) writes to {ctx.train_rows.parent} with split.json; {check}"
        )
    ]
    if ctx.unused:
        rides = (
            (
                "--columns reads only the columns it names, so one it does not name is not "
                "read at all, and one it names that is not one of TRL's own fields rides "
                "beside each row, where a reward can read it"
            )
            if typed_cols
            else (
                "one that is not one of TRL's own fields still rides beside each row, where "
                "a reward can read it; --columns names the columns to read"
            )
        )
        out.append(f"not trained on: the column(s) {', '.join(ctx.unused)} of your data ({rides})")
    return out + notes
