"""The rows of ``actuator train``: mixed, cut into those that train and those that judge, written."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from actuator.data.rows import hub_parts, mixed, write_split
from actuator.eval.spec import HELDOUT
from actuator.recipes.pipeline.heldout import HeldOut, hold_back, query_group_by
from actuator.recipes.schema import HEADS, ApplianceRecipe
from actuator.recipes.train.render import Note, note, refusal

if TYPE_CHECKING:
    from actuator.recipes.train.compile import Request


def mix_weights(text: str | None, sources: int) -> list[float] | None:
    if text is None:
        return None
    if sources < 2:
        raise refusal(
            f"--mix-weights {text} says how to mix several datasets, and you gave one. Give several "
            "(actuator train A.jsonl B.jsonl --mix-weights 0.7,0.3), or leave out --mix-weights."
        )
    try:
        weights = [float(part) for part in text.split(",")]
    except ValueError:
        weights = []
    if len(weights) != sources or not all(math.isfinite(w) and w > 0 for w in weights):
        such = ",".join(["1"] * sources)
        raise refusal(f"--mix-weights {text}: give one positive number per dataset, as {such}.")
    return weights


def cut(request: Request, recipe: ApplianceRecipe) -> HeldOut:
    """The rows as a run of ``recipe`` divides them."""
    rows = request.rows
    source = " and ".join(request.specs)
    if recipe.transform.kind in HEADS:  # their trainers hold back examples themselves
        return HeldOut(source, rows, {"train": list(range(len(rows.rows))), "unseen": []}, {})
    return hold_back(recipe, rows, source, dev=request.args.dev, may_call=True)


def write(request: Request, held: HeldOut, recipe: ApplianceRecipe, checks: list[str]) -> dict:
    """Write the parts where the run reads them, and refuse rows that repeat what ``checks`` ask."""
    train = held.parts["train"]
    seed = recipe.run.seed
    mix = None
    if len(request.sources) > 1:
        train, mix = mixed(train, request.sources, weights=request.weights, seed=seed)
    files = zip(request.specs, request.files, strict=True)
    record = write_split(
        held.rows,
        {**held.parts, "train": train},
        request.train_file.parent,
        source=" + ".join(spec if path is None else str(path.resolve()) for spec, path in files),
        seed=seed,
        fractions=held.fractions,
        evals=checks,
        columns=request.columns,
        mix=mix,
        system_prompt=recipe.transform.system_prompt,
        group_by=query_group_by(request.kind, held.rows.rows),
    )
    for spec, check in record["contamination"].items():
        _refuse_overlap(request, spec, check, train)
    return record


def _refuse_overlap(request: Request, spec: str, check: dict[str, Any], train: list[int]) -> None:
    """Refuse training rows that repeat the questions of a test."""
    other = "Judge with another test (--eval heldout, your own unseen rows)"
    if check["status"] == "overlap":
        named = zip(request.specs, request.sources, strict=True)
        names = [f"{at + 1} of {name}" for name, source in named for at in range(len(source.rows))]
        rows = ", ".join(names[train[row]] for row in check["overlapping_rows"])
        shown = "; ".join(
            f"test question {m['item'] + 1} ({m['prompt'][:60]!r}), {m['score']:.0%} covered"
            for m in check["matches"][:10]
        )
        why = f"Training rows {rows} repeat questions of the test, {spec} ({shown})"
        raise refusal(f"{why}. {other}, or remove those rows.")
    if check["status"] != "clean":
        why = f"The training rows could not be checked against {spec}: {check['reason']}"
        raise refusal(f"{why}. {other}, or fix that.")


def said_of_data(request: Request, held: HeldOut) -> str:
    """How many rows train, how they were read and mixed, and what of them is not trained on."""
    parts = held.parts
    judge = {"unseen": "held back to judge the model", "dev": "to choose the best checkpoint"}
    sizes = [f"{len(parts[name])} {why}" for name, why in judge.items() if parts.get(name)]
    said = [f"{len(parts['train'])} of your {len(held.rows.rows)} rows train", *sizes]
    text = ", ".join(said) if sizes else f"{said[0]}, and none are held back"
    if len(request.sources) > 1:
        text += "; mixed as data/split.json records"
    read = held.rows.auto_mapped
    if read:
        named = ", ".join(f"{column} as {role}" for column, role in read.items())
        text += f"; read {named} (--columns names others)"
    unread = request.unread_columns()
    if unread:
        text += f"; not trained on: {', '.join(unread)}"
    return text


def about_the_hub(request: Request) -> list[Note]:
    """What to know of rows that are read from the Hub: they may change, or be an old copy."""
    notes = []
    for spec, path, source in zip(request.specs, request.files, request.sources, strict=True):
        if path is not None or source.shape == "tasks":
            continue
        repo, _, _, revision = hub_parts(spec)
        if revision is None:
            said = f"the dataset {repo} is read as it is today, so a later run may read other rows"
            notes.append(note(said, f": give it as {spec}@<revision>"))
        if not source.revision_verified:
            said = f"the Hub did not answer for {spec}, so this computer's copy is read"
            notes.append(note(said))
    return notes


def tests_of(recipe: ApplianceRecipe) -> list[str]:
    """The checks a run makes on questions that no training row may repeat."""
    return [name for name in recipe.probes if name != HELDOUT]
