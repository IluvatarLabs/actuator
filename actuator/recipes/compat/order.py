"""The order of steps: which wait for which, which come too early, and an order that fits."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, permutations

from actuator.recipes.compat.flow import awaited
from actuator.recipes.compat.step import Asked, Input, Step
from actuator.recipes.contracts import PACKED, WEIGHTS, CompatFinding, refuse, warn
from actuator.recipes.registry import FIRST_THEN, STAGE_LABELS, STAGE_ORDER
from actuator.recipes.train.steps import placeholder_owner

_EDITS = ("abliterate", "heal", "steer")
_WRITES = ("quantize", *(f"quantize_{form}" for form in PACKED))
# Where the reason is more than the place of a step: what is written first, what has to come before
# it, and why.
_WHY: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (("recover_eora",), (), "the repair fits the weights as they were"),
    (("merge_base",), ("coopt",), "`coopt` improves an adapter, which a merge dissolves"),
    (_WRITES, _EDITS, "an edit needs the 16-bit weights"),
    (("rotate",), _EDITS, "a rotation moves what the edit looks for"),
    ((), ("vocab_adapt",), "training has to learn the words"),
)


def belongs_before(late: Step, early: Step) -> bool:
    """Whether ``late``, which is written after ``early``, has to run before it."""
    one = late.block
    other = early.block
    if (one.kind, other.kind) in FIRST_THEN or other.kind == "bundle" != one.kind:
        return True
    if other.kind == "merge_base" and one.stage in (1, 2):
        return one.kind == "coopt"  # else training goes on with the merged model
    return one.place < other.place


def _reason(late: Step, early: Step) -> str:
    for firsts, thens, why in _WHY:
        if early.kind in (firsts or (early.kind,)) and late.kind in (thens or (late.kind,)):
            return why
    first, then = (STAGE_LABELS[STAGE_ORDER[step.block.stage]] for step in (late, early))
    same = f"`{early.kind}` works on what `{late.kind}` leaves"
    return same if first == then else f'"{first}" comes before "{then}"'


def _ring(asked: Asked) -> tuple[str, ...]:
    """Steps whose inputs wait for each other; empty where none do."""
    waits = {step.id: {entry.step for entry in step.inputs} - {""} for step in asked.steps}
    try:
        TopologicalSorter(waits).prepare()
    except CycleError as ring:
        return tuple(dict.fromkeys(ring.args[1]))
    return ()


def sorted_ids(asked: Asked) -> tuple[str, ...]:
    """The steps as they are written, each after those it waits for; empty where none fits."""
    steps = asked.steps
    known = {step.id for step in steps}
    waits = {step.id: {entry.step for entry in step.inputs} & known for step in steps}
    if _ring(asked):
        return ()

    def follows(one: str, other: str) -> bool:
        return other in waits[one] or any(follows(before, other) for before in waits[one])

    # What a step reads by name, what has its place before it, and the weights it takes.
    turned = (pair for a, b in combinations(steps, 2) for pair in ((b, a), (a, b)))
    needed = [(maker.id, step.id) for step in steps for maker in steps if _reads(step, maker)]
    needed += [(one.id, other.id) for one, other in turned if belongs_before(one, other)]
    needed += [(made.step, step.id) for step in steps for _, made in step.taken]
    needed += [(step.start.step, step.id) for step in steps if step.start]
    for first, then in needed:
        if first in known and first != then and not follows(first, then):
            waits[then].add(first)
    out: list[str] = []

    def put(name: str) -> None:
        if name not in out:
            for step in steps:
                if step.id in waits[name]:
                    put(step.id)
            out.append(name)

    for step in steps:
        put(step.id)
    return tuple(out)


def _reads(step: Step, maker: Step) -> bool:
    return maker.kind in (placeholder_owner(name) for name in awaited(step))


def canonical_order(asked: Asked) -> tuple[str, ...]:
    """The blocks of a list, or the steps of a pipeline, in the order they have to run."""
    if asked.pipe is not None:
        return sorted_ids(asked)
    return tuple(step.kind for step in sorted(asked.steps, key=lambda step: step.block.order))


def check_order(asked: Asked) -> Iterator[CompatFinding]:
    """Every two steps that are the wrong way round. A list of blocks is put in order for you."""
    ring = _ring(asked)
    if ring:
        found = refuse(
            "step_dependency_cycle",
            f"The steps {' and '.join(f'`{name}`' for name in ring)} wait for each other.",
            "Remove one of the inputs that name the other.",
        )
        yield replace(found, stage_ids=ring)
    told = {*permutations(ring, 2)}
    for step in asked.steps if asked.pipe else ():
        earlier = {before.id for before in step.before}
        for entry in step.inputs:
            pair = (entry.step, step.id)
            if entry.step and entry.step not in earlier and pair not in told:
                told.add(pair)
                yield _miswired(asked, step, entry)
        for name in awaited(step):
            kind = placeholder_owner(name)
            if step.kind != kind and not step.after(kind):
                maker = next((s for s in asked.steps if s.kind == kind), None)
                told |= {(maker.id, step.id)} if maker else set()
                how = (
                    f"Move step `{maker.id}` before it." if maker else f"Add a `{kind}` step first."
                )
                said = f"{step.named} reads `${name}`, and no `{kind}` step before it makes it."
                yield refuse(f"{name}_order", said, how)
    for early, late in combinations(asked.steps, 2):
        if (late.id, early.id) in told or not belongs_before(late, early):
            continue
        one = early.id or early.kind
        other = late.id or late.kind
        found = refuse(
            "stage_order_violation",
            f"`{one}` comes before `{other}`, and {_reason(late, early)}.",
            f"Move `{other}` before `{one}`.",
        )
        ids = (early.id, late.id) if early.id else ()
        # List checks block on invalid order; pipeline FIRST_THEN is advisory unless miswired.
        advisory = asked.pipe is not None and (late.kind, early.kind) in FIRST_THEN
        state = "ordered" if asked.pipe is None or advisory else "incompatible"
        yield replace(
            found,
            state=state,
            blocks_run=not advisory,
            stage_ids=ids,
            block=late.kind,
            other=early.kind,
        )


def _miswired(asked: Asked, step: Step, entry: Input) -> CompatFinding:
    """An input from a step that comes later, is switched off, or does not exist."""
    named = entry.step
    known = [other.id for other in asked.steps]
    kind = "forward" if named in known else "disabled" if named in asked.skipped else "unknown"
    said, remedy = {
        "forward": ("comes later", f"Move `{named}` before `{step.id}`."),
        "disabled": ("is switched off", f"Switch `{named}` on, or remove that input."),
        "unknown": ("is not in this recipe", f"Name one of `{'`, `'.join(known)}`."),
    }[kind]
    return refuse(
        f"{kind}_step_reference",
        f"{step.named} takes `{entry.key}` from step `{named}`, which {said}.",
        remedy,
        stages=[step.id, named],
    )


def check_unused(step: Step) -> Iterator[CompatFinding]:
    """An adapter that was trained, and that nothing uses or delivers."""
    pipe = step.asked.pipe
    kinds = {made.kind for made in step.leaves} & {*WEIGHTS} - {"merged"}
    if not (pipe and step.trains and kinds) or pipe.delivery_step().id == step.id:
        return
    for other in step.asked.steps:
        named = [entry.step for entry in other.inputs] + [made.step for _, made in other.taken]
        if step.id in named or (other.start and other.start.step == step.id):
            return
    yield warn(
        "adapter_unused",
        f"No later step uses the adapter of step `{step.id}`, and it is not delivered.",
        "Wire it into the next step, or remove the step.",
    )
