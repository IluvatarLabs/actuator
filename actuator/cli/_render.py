"""Deterministic text rendering for the CLI. No LLM, no clock, no randomness.

Everything here is a pure function of its input, so the same recipe or the same
receipt renders to the same bytes forever — which is what makes ``diff`` a usable
tool against two runs and what stops a "narrative" from quietly becoming a claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "explain_plain",
    "heading",
    "labelled",
    "render_account",
    "render_plan",
    "render_refusal",
    "render_validation",
    "row",
    "rule",
]

WIDTH = 78
LABEL = 10
"""The label column of the short account ``train``, ``run``, ``resume`` and ``export`` print by
default."""


def rule(char: str = "=") -> str:
    return char * WIDTH


def heading(text: str) -> str:
    return f"\n{text}"


def row(label: str, value: object, *, indent: int = 2) -> str:
    pad = " " * indent
    return f"{pad}{label:<{30 - indent}} {value}"


def labelled(label: str, lines: Sequence[str]) -> list[str]:
    """``label`` in the account's label column before the first of ``lines``, the rest under
    it."""
    return [f"{label if index == 0 else '':<{LABEL}}{line}" for index, line in enumerate(lines)]


def explain_plain(run_dir: str | Path) -> str:
    """The account's last ``Next`` command, after a finished run and after Ctrl-C once the run
    had ended: ``explain --plain``, the report in plain sentences
    (``narrate.render_receipt_plain``), which names no controller the run did not have."""
    return f"actuator explain {run_dir} --plain   (how the run went, in plain words)"


_DOING = {
    "sft": ("learning from your examples", "SFT"),
    "dpo": ("learning from your better and worse answers", "DPO"),
    "orpo": ("learning from your better and worse answers", "ORPO"),
    "kto": ("learning from your answers marked good or bad", "KTO"),
    "grpo": ("practising on your prompts, scored by a reward", "GRPO"),
    "distill": ("learning from a teacher model", "distillation"),
    "reward": ("learning to score answers", "a reward model"),
}
"""Each ``transform.kind`` in words, then the method's own name for a reader who knows it."""


def render_plan(
    recipe: Any,
    *,
    folder: str | Path,
    data: str,
    split: Mapping[str, Any] | None,
    where: str,
    notes: Sequence[str] = (),
) -> list[str]:
    """What a run is about to do, before it starts: its folder, its data (with the counts of
    the data step's record, ``split``, when the dataset is a split the data step wrote), the
    model, the kind of training with its length and named recipes, where it trains, any
    check it is judged on besides the held-back examples, and a line for each warning: the
    record's own (a revision the data step could not verify, columns not trained on), then
    ``notes``."""
    from actuator.eval.heldout import MAX_ROWS
    from actuator.eval.spec import HELDOUT
    from actuator.recipes.schema import hub_source

    probes = [entry.probe for entry in recipe.preserve]
    if split is not None:
        held = len(split["unseen"])
        rows = "tasks" if split.get("shape") == "tasks" else "examples"  # tasks: a task set's split
        data += f": {split['rows']:,} {rows}; {held:,} held back"
        if HELDOUT not in probes:
            data += " from training"
        elif held <= MAX_ROWS:
            data += " to test the result"
        else:  # the held-out check scores a fixed sample of them (eval/heldout.py)
            data += f", {MAX_ROWS} of them to test the result"
        if split.get("dev"):  # never trained on; they choose a checkpoint under select_best only
            dev = len(split["dev"])
            data += (
                f", and {dev:,} to choose the best point in training"
                if recipe.trainer_settings.select_best
                else f", and {dev:,} more not trained on"
            )
    doing, method = _DOING[recipe.transform.kind]
    if recipe.lora is not None:
        method += " with LoRA"
    epochs = recipe.budget.epochs
    length = (
        f"{epochs} pass{'es' if epochs > 1 else ''} over the data"
        if epochs
        else f"{recipe.budget.steps} steps"
    )
    named = recipe.named_recipes
    which = "" if named is None else " then ".join(f"the {n} recipe" for n in named.names) + ": "
    out = [
        *labelled("Folder", [str(folder)]),
        *labelled("Data", [data]),
        *labelled("Model", [hub_source(recipe.model)[0]]),
        *labelled("Training", [f"{which}{doing} ({method}), {length}, on {where}"]),
    ]
    others = [probe for probe in probes if probe != HELDOUT]
    if others:
        also = "also " if HELDOUT in probes else ""
        out += labelled("Tested", [f"{also}on {', '.join(others)}, against the original model"])
    said = []
    if split is not None and split.get("revision_verified") is False:
        said.append(
            "the Hub could not be asked (or offline mode is on), so the copy of the data already "
            "on this computer was read, which may not be the revision you pinned"
        )
    unused = list((split or {}).get("unused_columns") or ())
    riding: list[str] = []  # on GRPO, the unused columns that reach the reward
    if unused and recipe.transform.kind == "grpo":
        # The data step's rule (`rows.Validated.unused_columns`, `rows._map`): a column rides
        # beside each row to the reward unless TRL reads its name as a field; under a --columns
        # mapping only a column it names is read, and it rides under the name it is given.
        from actuator.data.rows import _TRL_KEYS

        mapping = split.get("columns") if split else None
        if mapping:
            named = {
                part: target
                for source, target in mapping.items()
                for part in (source, *source.split("+"))  # `a+b=x` joins the columns a and b
            }
            riding = [c for c in unused if c in named and named[c] not in _TRL_KEYS]
        else:
            riding = [c for c in unused if c not in _TRL_KEYS]
    for columns, reward in ((riding, True), ([c for c in unused if c not in riding], False)):
        if columns:
            several = len(columns) > 1
            what = (
                f"the reward may still read {'them' if several else 'it'}"
                if reward
                else "--columns names the columns to read"
            )
            said.append(
                f"your data's column{'s' if several else ''} {', '.join(columns)} "
                f"{'are' if several else 'is'} not trained on; {what}"
            )
    return out + labelled("Note", [*said, *notes])


def render_account(
    document: Mapping[str, Any],
    run_dir: str | Path,
    *,
    typed_flags: bool,
    recipe: str | None = None,
) -> list[str]:
    """A finished run in plain words, from its receipt: the result (where training ended, when
    before its last planned step; the plain register's sentences; the gate's verdict when it did
    not pass; the original model's scores reused from the cache, when they were, and the command
    that measures it again), how many ORPO pairs were shortened or left out to fit the length,
    when any were, the model it saved, or kept when the gate blocked its export, what to try
    when the model came out worse, and the next commands, the transformers call that loads a
    saved model among them. ``typed_flags``: ``actuator train``
    started the run, so what to try, and the length, are said in its flags; else in the recipe's
    keys, in ``recipe`` when given (the file to change, where the user named none: ``actuator
    resume``'s), else in the recipe the user ran."""
    from actuator.audit import narrate

    gate, export = document["ship_gate"], dict(document.get("export") or {})
    result = [*_ended_early(document), *narrate.plain_results(document)]
    if gate["status"] != "certified":
        result.append(narrate.plain_gate(document))
    if any(
        stage.get("name") == "baseline" and stage.get("status") == "cached"
        for stage in document.get("flow") or ()
    ):  # `flows.measure_reference` read the original model's scores from its cache
        from actuator.recipes.train import RECIPE_FILENAME

        # Only `actuator run` takes --no-cache. `train` and `resume` take none, and each wrote
        # the recipe it ran into the run's folder, which `actuator run` runs again.
        again = (
            "--no-cache"
            if not typed_flags and recipe is None
            else f"actuator run {Path(run_dir) / RECIPE_FILENAME} --no-cache --out <dir>"
        )
        result.append(
            "The original model's scores were reused from an earlier run with the same settings; "
            f"{again} measures it again."
        )
    out = labelled("Result", result)
    # ORPO's pairs bounded to the length before training (`methods.pairs_within`): the receipt
    # holds both counts on ORPO runs only.
    training = dict(document.get("training") or {})
    shortened, dropped = training.get("pairs_shortened"), training.get("pairs_dropped")
    if isinstance(shortened, int) and isinstance(dropped, int) and (shortened or dropped):
        length = "--max-length" if typed_flags else "training.max_length"
        were = "was" if dropped == 1 else "were"
        note = (
            f"{shortened} of your pairs had an answer shortened to fit the length ({length}), "
            f"and {dropped} {were} left out because the prompt alone fills it."
        )
        out += labelled("Note", [note])
    model = export.get("path") if export.get("performed") else None
    if model:
        out += labelled("Saved", [f"{model} (your model)"])
    elif export.get("refused"):  # the gate passed and the export itself failed
        out += labelled("Saved", [f"no model: {export['refused']}"])
    elif kept := narrate.kept_path(document):
        # The weights a blocked run kept, as its receipt names them (`export.kept`): the same
        # rule as the plain sentence's "kept" above. `actuator export` exports them only when
        # given --export-anyway.
        out += labelled(
            "Kept", [f"{kept} (your model; actuator export exports it with --export-anyway)"]
        )
    if any(check["verdict"] == "regressed" for check in gate["checks"]):
        out += labelled(
            "Try",
            [
                "again with fewer steps (--steps), a lower learning rate (--learning-rate), "
                "more examples or another model (--model)"
                if typed_flags
                else "again with fewer steps (budget.steps) or a lower learning rate "
                f"(training.learning_rate) in {recipe or 'the recipe'}, more examples or another "
                "model"
            ],
        )
    if not model:  # nothing exported: a blocked run's kept weights go out by --export-anyway
        commands = []
    else:
        from actuator.adapters.loading import holds_processor, loader_names

        # The transformers call that loads it, as `actuator export` names its own, by the
        # loading module's one rule: an export that holds a processor is an image-text model's.
        kind = dict(document.get("run") or {}).get("transform")
        images = holds_processor(model)
        load, encode = loader_names(kind, images=images)
        loads = f"{load}.from_pretrained({model!r}) loads it" + (
            f", with {encode}.from_pretrained({model!r})" if images else ""
        )
        if kind == "reward":  # it scores, not chats
            scores = "PROMPTS: a file of prompts; your model scores the answers written to them"
            commands = [f"actuator train PROMPTS --reward rm:{model}   ({scores})", loads]
        else:
            commands = [f"actuator chat {model}", loads]
    return out + labelled("Next", [*commands, explain_plain(run_dir)])


def _ended_early(document: Mapping[str, Any]) -> list[str]:
    """Where training ended, when it ended before its last planned step, in one sentence, and the
    checks during training that halted it (``interventions``). Read from the trainer's own record,
    with control attached or omitted: ``training.steps``, the step it reached (transformers'
    ``global_step``, which a resumed run takes up from its checkpoint; on the mlx engine, mlx-lm's
    last report, which it prints at its last step), against ``training.max_steps``, the whole
    run's last step. transformers ends a run at its last step by the same comparison (5.15.1
    ``trainer_callback.py:592-593``). The contract's count (``traded.steps_run``) is not read: it
    counts only the steps this process trained, so a resumed run that finished would read as
    ended early."""
    training = dict(document.get("training") or {})
    ran, planned = training.get("steps"), training.get("max_steps")
    if not (isinstance(ran, int) and isinstance(planned, int) and ran < planned):
        return []
    halts = dict.fromkeys(
        str(row.get("controller"))
        for row in document.get("interventions") or ()
        if row.get("verb") == "halt" and row.get("honoured")
    )
    why = f": a check during training halted it ({', '.join(halts)})" if halts else ""
    return [f"Training ended early, at step {ran} of {planned}{why}."]


def render_refusal(
    exc: BaseException, origin: Mapping[str, str] | None = None, *, verbose: bool = False
) -> list[str]:
    """One anticipated refusal, in the operator's own vocabulary; with ``verbose`` (``-v``), the
    refusal's class on a line of its own under it, for a reader of the code.

    Two jobs. The first is that it renders at all: an anticipated refusal reaches
    the terminal as its message, not as a stack trace, and some of them (``FlowError``)
    carry a carefully written operator message naming the fix that a traceback
    after a model has already been loaded would bury.

    The second is the **origin map**. The contract refuses in its own vocabulary —
    *"controller 'anchor' reads signal 'probe/drift', which is not in the declared
    read surface"* — and every symbol in that sentence was invented by the
    compiler. ``CompiledRecipe.origin`` knows which appliance key produced each
    one. Substitution happens on the rendered text here, so it reaches every
    refusal family, on ``run`` (a real ``PreflightError``) as on ``validate``,
    rather than only the ones that carry findings.
    """
    text = str(exc)
    for emitted, appliance in sorted(
        (origin or {}).items(), key=lambda kv: -len(kv[0])
    ):
        symbol = emitted.split(".", 1)[-1]
        if symbol and symbol != appliance and symbol in text:
            text = text.replace(f"'{symbol}'", f"'{symbol}' ({appliance})")
    out = [f"error: {text}"]
    if verbose and type(exc).__name__ not in ("CompileError", "RecipeValidationError"):
        out.append(f"  ({type(exc).__name__})")
    return out


def _budget(budget: Any) -> str:
    """The run's length. A recipe that states epochs is compiled to steps as it is read, with
    the launch's processes (``WORLD_SIZE``, ``schema._with_epochs_compiled``); read here outside
    a launch, that is one process's count, and ``run --gpus N`` trains each step on N processes'
    batches, so its processes count fewer steps for the same epochs."""
    steps = f"{budget.steps} optimizer steps"
    if getattr(budget, "epochs", None) is None:
        return steps
    return f"{steps} ({budget.epochs} epoch(s), counted for one process; --gpus N takes fewer)"


def _setpoint_line(compiled: Any, controller_id: str) -> str | None:
    """What this controller is steering at, in the operator's own words."""
    for note in compiled.notes:
        if note.startswith(f"controllers.{controller_id}:"):
            return note.split(": ", 1)[1]
    block = compiled.block(controller_id) or {}
    setpoint = block.get("setpoint")
    if isinstance(setpoint, Mapping):
        if setpoint.get("kind") == "band":
            return f"band [{setpoint['lo']}, {setpoint['hi']}]"
        return f"absolute {setpoint.get('value')}"
    predicate = block.get("predicate")
    if isinstance(predicate, Mapping):
        threshold = predicate.get("threshold", predicate.get("delta"))
        return f"{predicate.get('kind')}({threshold})"
    return None


def render_validation(compiled: Any, bindings: Sequence[Any], report: Any) -> list[str]:
    """The ``actuator validate`` screen."""
    recipe = compiled.recipe
    out: list[str] = [
        rule(),
        "  Actuator — recipe validation (no plant, nothing was run)",
        rule(),
        row("recipe", recipe.source),
        row("model", recipe.model),
        row(
            "transform",
            f"{recipe.transform.kind} on {recipe.transform.dataset} "
            f"via {recipe.transform.backend}",
        ),
        row("budget / seed", f"{_budget(recipe.budget)}  ·  seed {recipe.run.seed}"),
        row("compute / report", f"{recipe.compute}  ·  {recipe.report}"),
    ]

    out.append(heading("  PROPERTIES TO PRESERVE"))
    for index, entry in enumerate(recipe.preserve):
        tail = "invariant — feeds the ship-gate" if entry.setpoint.is_invariant else "target"
        out.append(row(f"  [{index}] {entry.probe}", f"{entry.setpoint.text}   ({tail})"))
        if entry.sensor is not None:
            wire = compiled.sensors[_wire_of(compiled, entry.sensor)]
            out.append(
                row(
                    "      sensor",
                    f"{wire.registry}  ->  wire {wire.wire}"
                    + (f" (variant {wire.variant})" if wire.variant else ""),
                    indent=2,
                )
            )
        else:
            out.append(row("      sensor", "none — measured at the ends of the run only"))

    out.append(heading("  CONTROLLERS AS THEY WOULD BIND"))
    # Composed children first: a loop the operator declared can end up INSIDE an
    # override selector (the entropy_floor guardrail preset relaxes an anchoring
    # loop), and `bindings` only carries what the contract binds -- the selector.
    # Rendering only those would leave the operator's own law, mode, bounds, gains
    # and pending setpoint nowhere on the screen that exists to show them.
    for cid, block, parent in compiled.loops():
        if parent is None:
            continue
        out.append(
            row(
                f"  {cid}",
                f"{'child of ' + parent:<10} k_p={block.get('k_p')} k_i={block.get('k_i')}"
                f"   <- {compiled.origin.get('controllers.' + cid, '-')}",
            )
        )
        setpoint = _setpoint_line(compiled, cid)
        if setpoint:
            out.append(row("      setpoint", setpoint))
    for binding in bindings:
        origin = compiled.origin.get(f"controllers.{binding.controller_id}", "-")
        verbs = f"  verbs={sorted(binding.verbs)}" if binding.verbs else ""
        out.append(
            row(
                f"  {binding.controller_id}",
                f"{binding.kind:<10} mode={binding.mode}{verbs}   <- {origin}",
            )
        )
        setpoint = _setpoint_line(compiled, binding.controller_id)
        if setpoint:
            out.append(row("      setpoint", setpoint))

    if compiled.config.get("knobs"):
        out.append(heading("  ACTUATED SCALARS (bounds, never operating points)"))
        for name, spec in compiled.config["knobs"].items():
            writers = [w.get("controller") for w in spec.get("writers", ())]
            out.append(row(f"  {name}", f"[{spec['min']}, {spec['max']}]  writer(s)={writers}"))

    out.append(heading("  PREFLIGHT"))
    out.append(row("verdict", getattr(report, "verdict", "n/a")))
    findings = compiled.explain(report)
    for line in findings:
        out.append(row("", line))
    if not findings:
        out.append(row("", "no findings"))

    out.extend(_capability_block(compiled))

    out.append(heading("  VERDICT"))
    if compiled.unresolved:
        out.append(
            row(
                "pending calibration",
                f"{len(compiled.unresolved)} setpoint(s): {list(compiled.unresolved)} — "
                f"resolved once, at SETPOINT_CAL",
            )
        )
    if compiled.ungained:
        out.append(
            row(
                "pending plant ID",
                f"{len(compiled.ungained)} PI gain set(s): {list(compiled.ungained)} — "
                f"bounded PRBS -> RLS -> SIMC, promoted only after AUTHORIZE",
            )
        )
    out.append(row("probe packs", list(compiled.probes) or "none"))
    out.append(row("ship-gate invariants", list(compiled.invariants) or "none"))
    out.append(rule())
    return out


def _wrapped(text: str, width: int = 68) -> list[str]:
    import textwrap

    return textwrap.wrap(text, width=width) if text else []


def _capability_block(compiled: Any) -> list[str]:
    """What was matched against the backend, and what genuinely needs a plant.

    ``preflight_only`` runs with no host, so on its own it would give every recipe
    — including ones that crash at run — the identical ``incomplete`` verdict and
    exit 0. ``actuator validate`` cannot construct a host either, because it has to
    reach a verdict with no trainer stack.

    What it *can* do is match against a **declared** capability table, which is
    what ``compile_recipe`` does: every signal, verb and knob this recipe
    requires has already been matched against
    :mod:`actuator.recipes.backends`, and reaching this line means it matched.
    The second half of the block is the honest remainder — what still needs a
    live plant, named rather than left as a silence an operator reads as a pass.
    """
    from actuator.recipes.backends import BACKENDS
    from actuator.recipes.presets import preset as resolve_preset

    backend = BACKENDS.get(compiled.recipe.transform.backend)
    if backend is None:  # pragma: no cover - compile refuses an unknown backend
        return []
    out = [heading("  CHECKED  (against the backend capability table, no plant)")]
    out.append(row("backend", f"{backend.name}   ({len(backend.producers)} producible signals)"))
    signals = sorted(compiled.config.get("signals", {}))
    out.append(row("signals matched", signals or "none"))
    for wire in signals:
        # What each declared signal is actually read FROM, as the producer rows
        # carry it: a field carried and never printed tells the operator nothing.
        producer = backend.producers.get(wire)
        if producer is not None and producer.note:
            out.append(row(f"    {wire}", producer.note, indent=2))
    out.append(row("knobs matched", sorted(compiled.config.get("knobs", {})) or "none"))
    out.append(row("verbs declared by host", sorted(backend.verbs)))

    if compiled.recipe.guardrails:
        out.append(heading("  GUARDRAIL PRESETS  (what each one ships, in its own words)"))
        for index, name in enumerate(compiled.recipe.guardrails):
            preset = resolve_preset(name)  # shipped first, then installed packs
            out.append(row(f"  guardrails[{index}]", name))
            # `Preset.notes` carries the honest limitations -- which rung of a
            # preset's ladder actually ships, what a preset needs from its host --
            # and is printed here, because a disclosure nobody is shown is not a
            # disclosure.
            for line in _wrapped(preset.notes):
                out.append(row("", line, indent=6))
    out.append(heading("  NOT CHECKED  (needs a live plant)"))
    out.append(
        row(
            "sensor qualification",
            "the correlation gate runs on measured data; every compiled "
            "signal is qualified=False here, so an 'active' controller WILL be "
            "capped at guard",
        )
    )
    out.append(
        row(
            "seam probes",
            "the TRL adapter re-verifies its trainer seams at attach; a version "
            "skew shows up there, not here",
        )
    )
    out.append(
        row(
            "reachability",
            "SETPOINT_CAL measures whether the fast PV moves at all; a recipe can "
            "compile and still resolve no setpoint, and a controller it cannot "
            "resolve is switched OFF for the steered run rather than left at a "
            "placeholder",
        )
    )
    if compiled.ungained:
        out.append(
            row(
                "plant identification",
                "the live calibration stage must measure a bounded PRBS response "
                "and pass the AUTHORIZE K-SNR and actuator-authority tests; validation "
                "has no plant, so no gain is inferred here",
            )
        )
    if "envelope/deviation" in compiled.config.get("signals", {}):
        # The one dependency in this build that cannot be settled without running
        # something: an envelope band IS the WARM window's measured range. Said
        # here so a refusal after the reference measurement is a disclosed
        # possibility rather than a surprise.
        out.append(
            row(
                "envelope band",
                "envelope_breach's band comes from the range SETPOINT_CAL measures; "
                "a WARM window that records no range will REFUSE this run after the "
                "reference measurement, because a band with no provenance is a "
                "number a guardrail would act on and nobody could check",
            )
        )
    return out


def _wire_of(compiled: Any, registry_name: str) -> str:
    for wire, binding in compiled.sensors.items():
        if binding.registry == registry_name:
            return wire
    raise KeyError(registry_name)  # pragma: no cover - compile guarantees the entry
