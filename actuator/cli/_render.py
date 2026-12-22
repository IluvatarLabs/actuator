"""Deterministic text rendering for the CLI. No LLM, no clock, no randomness.

Everything here is a pure function of its input, so the same recipe or the same
receipt renders to the same bytes forever — which is what makes ``diff`` a usable
tool against two runs and what stops a narrative from quietly becoming a claim.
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
    """The account's last ``Next`` command, after a finished run."""
    return f"actuator explain {run_dir} --plain   (how the run went, in plain words)"


_DOING = {
    "sft": ("learning from your examples", "SFT"),
    "dpo": ("learning from your better and worse answers", "DPO"),
    "orpo": ("learning from your better and worse answers", "ORPO"),
    "kto": ("learning from your answers marked good or bad", "KTO"),
    "grpo": ("practising on your prompts, scored by a reward", "GRPO"),
    "distill": ("learning from a teacher model", "distillation"),
    "self_distill": ("learning from the hints in your examples", "self-distillation"),
    "reward": ("learning to score answers", "a reward model"),
    "embed": ("learning semantic search embeddings", "embeddings"),
    "rerank": ("learning to rerank search results", "a reranker"),
}
"""Each ``transform.kind`` in words, then the method's own name for a reader who knows it."""


def _model_name(model: str) -> str:
    from actuator.errors import ActuatorRefusal

    try:
        from actuator.recipes.schema import hub_source

        return hub_source(model)[0]
    except (ActuatorRefusal, ValueError, TypeError, OSError):
        return str(model).split("@", 1)[0]


def render_plan(
    recipe: Any,
    *,
    folder: str | Path,
    data: str,
    split: Mapping[str, Any] | None,
    where: str,
    notes: Sequence[str] = (),
    gpus: int = 1,
) -> list[str]:
    """What a run is about to do, before it starts."""
    from actuator.eval.heldout import MAX_ROWS
    from actuator.eval.spec import HELDOUT

    preserve = list(getattr(recipe, "preserve", ()) or ())
    probes = [getattr(entry, "probe", str(entry)) for entry in preserve]
    eval_mode = getattr(recipe, "eval_mode", "fast")
    if split is not None:
        held = len(split.get("unseen", ()))
        rows = "tasks" if split.get("shape") == "tasks" else "examples"
        data += f": {split['rows']:,} {rows}"
        if eval_mode == "none" or held == 0:
            data += " (evaluation skipped)"
        else:
            data += f"; {held:,} held back"
            if HELDOUT not in probes and eval_mode != "fast":
                data += " from training"
            elif held <= MAX_ROWS:
                data += " to test the result"
            else:
                data += f", {MAX_ROWS} of them to test the result"
        if split.get("dev"):
            dev = len(split["dev"])
            select_best = getattr(getattr(recipe, "trainer_settings", None), "select_best", False)
            data += (
                f", and {dev:,} to choose the best point in training"
                if select_best
                else f", and {dev:,} more not trained on"
            )
    kind = getattr(getattr(recipe, "transform", None), "kind", "sft")
    doing, method = _DOING.get(kind, (f"training ({kind})", kind.upper()))
    if getattr(recipe, "lora", None) is not None:
        method += " with LoRA"
    budget = getattr(recipe, "budget", None)
    epochs = getattr(budget, "epochs", None)
    steps = getattr(budget, "steps", None)
    if epochs:
        length = f"{epochs} pass{'es' if epochs > 1 else ''} over the data"
    elif steps:
        length = f"{steps} steps"
    else:
        length = "auto budget"
    named = getattr(recipe, "named_recipes", None)
    which = "" if named is None else " then ".join(f"the {n} recipe" for n in named.names) + ": "
    out = [
        *labelled("Folder", [str(folder)]),
        *labelled("Data", [data]),
        *labelled("Model", [_model_name(recipe.model)]),
        *labelled("Training", [f"{which}{doing} ({method}), {length}, on {where}"]),
    ]
    eval_parts = [f"mode={eval_mode}"]
    if getattr(recipe, "judge", None):
        eval_parts.append(f"judge={recipe.judge}")
    if getattr(recipe, "canary", False):
        eval_parts.append("canary=on")
    if getattr(recipe, "strict_gate", False):
        eval_parts.append("strict-gate=on")
    export_mode = getattr(recipe, "export_mode", "adapter")
    settings = getattr(recipe, "trainer_settings", None)
    engine = getattr(settings, "engine", None)
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    vllm_serves = is_dedicated_vllm_server(
        getattr(settings, "vllm_mode", None),
        use_vllm=getattr(settings, "use_vllm", False),
    ) and (
        kind == "grpo"
        or (kind == "distill" and bool(getattr(settings, "distill_on_policy", False)))
    )
    single_process_trl = (
        eval_mode in ("fast", "none")
        and gpus == 1
        and engine not in ("mlx", "unsloth")
        and not vllm_serves
    )
    held4_single_merged = (
        single_process_trl
        and export_mode == "merged"
        and getattr(recipe, "lora", None) is not None
        and (
            getattr(recipe, "quantization", None) is not None
            or getattr(settings, "experts_in_4bit", None) is True
        )
    )
    mode_label = "4-bit fast mode" if eval_mode == "fast" else "4-bit single-process mode"
    export_desc = (
        f"adapter ({mode_label} writes the adapter; run actuator export --merged or "
        "--eval strict --export merged for 16-bit merged weights)"
        if held4_single_merged
        else export_mode
    )
    out += labelled("Verdict", [f"{', '.join(eval_parts)}; export={export_desc}"])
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
    riding: list[str] = []
    if unused and kind == "grpo":
        from actuator.data.rows import _TRL_KEYS

        mapping = split.get("columns") if split else None
        if mapping:
            mapped = {
                part: target
                for source, target in mapping.items()
                for part in (source, *source.split("+"))
            }
            riding = [c for c in unused if c in mapped and mapped[c] not in _TRL_KEYS]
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
    """A finished run in plain words, from its receipt."""
    from actuator.audit import narrate

    gate = dict(document.get("ship_gate") or {})
    export = dict(document.get("export") or {})
    result = [*_ended_early(document), *narrate.plain_results(document)]
    if gate.get("status") not in (None, "certified") or narrate.canary_regressed(document):
        result.append(narrate.plain_gate(document))
    judged_note = narrate.plain_judged_note(document)
    if judged_note:
        result.append(judged_note)
    if any(
        stage.get("name") == "baseline" and stage.get("status") == "cached"
        for stage in document.get("flow") or ()
    ):
        recipe_name = "recipe.yaml"
        again = (
            "--no-cache"
            if not typed_flags and recipe is None
            else f"actuator run {Path(run_dir) / recipe_name} --no-cache --out <dir>"
        )
        result.append(
            "The original model's scores were reused from an earlier run with the same settings; "
            f"{again} measures it again."
        )
    out = labelled("Result", result or ["Training completed."])
    canary_line = narrate.plain_canary(document)
    if canary_line:
        out += labelled("Canary", [canary_line])
    training = dict(document.get("training") or {})
    shortened = training.get("pairs_shortened")
    dropped = training.get("pairs_dropped")
    if isinstance(shortened, int) and isinstance(dropped, int) and (shortened or dropped):
        length = "--max-length" if typed_flags else "training.max_length"
        were = "was" if dropped == 1 else "were"
        note = (
            f"{shortened} of your pairs had an answer shortened to fit the length ({length}), "
            f"and {dropped} {were} left out because the prompt alone fills it."
        )
        out += labelled("Note", [note])
    answers = training.get("answers")
    unscored = training.get("answers_unscored")
    if isinstance(answers, int) and isinstance(unscored, int) and unscored:
        causes = dict(training.get("unscored_causes") or {})
        by = ", ".join(f"{name} {count}" for name, count in sorted(causes.items()))
        were = "was" if unscored == 1 else "were"
        note = (
            f"{unscored} of the {answers} answers played in training {were} not scored because "
            f"their task failed in its container or verifier ({by}), so they trained nothing; "
            f"training's output names each (the run's training.log, or the terminal with -v)."
        )
        out += labelled("Note", [note])
    model = export.get("path") if export.get("performed") else None
    if model:
        out += labelled("Saved", [f"{model} (your model)"])
        export_note = str(export.get("note") or "").strip()
        if export.get("formats") == ["adapter"] and "--merged --out" in export_note:
            out += labelled("Note", [export_note])
    elif export.get("refused"):
        out += labelled("Saved", [f"no model: {export['refused']}"])
    else:
        kept = narrate.kept_path(document)
        if kept:
            out += labelled(
                "Kept", [f"{kept} (your model; actuator export exports it with --export-anyway)"]
            )
    if any(check.get("verdict") == "regressed" for check in gate.get("checks") or ()):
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
    if not model:
        commands: list[str] = []
    else:
        from actuator.adapters.loading import holds_processor, loader_names

        kind = dict(document.get("run") or {}).get("transform")
        if str(model).lower().endswith(".gguf"):
            base_ref = str(
                dict(document.get("run") or {}).get("model")
                or dict(document.get("model") or {}).get("name")
                or "<base.gguf>"
            )
            loads = f"llama-cli -m {base_ref!r} --lora {model!r}   (or llama-server --lora)"
        else:
            images = holds_processor(model)
            load, encode = loader_names(kind, images=images)
            loads = f"{load}.from_pretrained({model!r}) loads it" + (
                f", with {encode}.from_pretrained({model!r})" if images else ""
            )
        if kind == "reward":
            scores = "PROMPTS: a file of prompts; your model scores the answers written to them"
            commands = [f"actuator train PROMPTS --reward rm:{model}   ({scores})", loads]
        elif kind == "embed":
            commands = [
                (
                    "from sentence_transformers import SentenceTransformer; "
                    f"SentenceTransformer({model!r}).encode([...])"
                )
            ]
        elif kind == "rerank":
            commands = [
                (
                    f"from sentence_transformers import CrossEncoder; CrossEncoder({model!r}"
                    ").predict([(query, doc)])"
                )
            ]
        else:
            # The run's folder, as the guides give it: chat finds the model the run kept in it
            # (``quantize.kept_model``), export-adapter or export-native alike.
            commands = [f"actuator chat {run_dir}", loads]
    return out + labelled("Next", [*commands, explain_plain(run_dir)])


def _ended_early(document: Mapping[str, Any]) -> list[str]:
    """Where training ended, when it ended before its last planned step."""
    training = dict(document.get("training") or {})
    ran = training.get("steps")
    planned = training.get("max_steps")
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
    """One anticipated refusal, formatted cleanly without a stack trace."""
    text = str(exc)
    for emitted, appliance in sorted((origin or {}).items(), key=lambda kv: -len(kv[0])):
        symbol = emitted.split(".", 1)[-1]
        if symbol and symbol != appliance and symbol in text:
            text = text.replace(f"'{symbol}'", f"'{symbol}' ({appliance})")
    out = [f"error: {text}"]
    if verbose and type(exc).__name__ not in ("RecipeValidationError",):
        out.append(f"  ({type(exc).__name__})")
    return out


def _budget(budget: Any) -> str:
    if budget is None:
        return "auto"
    steps = getattr(budget, "steps", None)
    epochs = getattr(budget, "epochs", None)
    if epochs is not None and steps is not None:
        return (
            f"{steps} optimizer steps ({epochs} epoch(s), counted for one process; --gpus N "
            "takes fewer)"
        )
    if epochs is not None:
        return f"{epochs} epoch(s)"
    if steps is not None:
        return f"{steps} optimizer steps"
    return "auto"


def render_validation(
    recipe_or_compiled: Any,
    bindings: Sequence[Any] = (),
    report: Any = None,
    notes: Sequence[str] = (),
) -> list[str]:
    """The ``actuator validate`` screen — clean, deterministic, zero GPU required. ``notes`` are
    said as warnings after the report's own (the standing processor note)."""
    recipe = getattr(recipe_or_compiled, "recipe", recipe_or_compiled)
    transform = getattr(recipe, "transform", None)
    settings = getattr(recipe, "trainer_settings", None)
    run_section = getattr(recipe, "run", None)

    target = getattr(transform, "environment", None) or getattr(transform, "dataset", "-")
    engine = getattr(settings, "engine", "actuator")
    seed = getattr(run_section, "seed", 0)
    source = getattr(recipe, "source", "<recipe>")
    report_path = getattr(recipe, "report", "runs/")

    out: list[str] = [
        rule(),
        "  Actuator — recipe validation (read-only, nothing was run)",
        rule(),
        row("recipe", source),
        row("model", getattr(recipe, "model", "-")),
        row(
            "transform",
            f"{getattr(transform, 'kind', 'sft')} on {target} via engine={engine}",
        ),
        row("budget / seed", f"{_budget(getattr(recipe, 'budget', None))}  ·  seed {seed}"),
        row("report", report_path),
    ]

    eval_mode = getattr(recipe, "eval_mode", "fast")
    export_mode = getattr(recipe, "export_mode", "adapter")
    strict_gate = bool(getattr(recipe, "strict_gate", False))
    canary = bool(getattr(recipe, "canary", False))
    judge = getattr(recipe, "judge", None)
    out.append(heading("  EVALUATION & EXPORT"))
    out.append(row("eval mode", eval_mode))
    out.append(row("export mode", export_mode))
    out.append(
        row("ship-gate", "strict (blocks export on regression)" if strict_gate else "advisory")
    )
    if canary:
        out.append(row("canary", "enabled (general-capability forgetting check)"))
    if judge:
        out.append(row("judge", judge))

    preserve = list(getattr(recipe, "preserve", ()) or ())
    if preserve:
        out.append(heading("  EVALUATION CHECKS"))
        for index, entry in enumerate(preserve):
            probe = getattr(entry, "probe", str(entry))
            setpoint = getattr(getattr(entry, "setpoint", None), "text", "no-regression")
            out.append(row(f"  [{index}] {probe}", setpoint))

    control = getattr(recipe, "control", None)
    out.append(heading("  CLOSED-LOOP CONTROL"))
    if isinstance(control, Mapping) and control:
        active = [k for k, v in control.items() if v is not None and k != "enabled"]
        out.append(row("ml-native hooks", ", ".join(active) if active else "none (omitted)"))
    else:
        out.append(row("ml-native hooks", "none (omitted)"))

    if bindings:
        out.append(heading("  BINDINGS"))
        for binding in bindings:
            cid = getattr(binding, "controller_id", str(binding))
            mode = getattr(binding, "mode", "active")
            out.append(row(f"  {cid}", f"mode={mode}"))

    warnings = list(getattr(report, "warnings", ()) or ()) if report is not None else []
    warnings += notes
    errors = list(getattr(report, "errors", ()) or ()) if report is not None else []
    ok = getattr(report, "ok", True) if report is not None else not errors
    out.append(heading("  STATUS"))
    out.append(row("verdict", "valid" if ok and not errors else "invalid"))
    for warning in warnings:
        out.append(row("warning", warning))
    for error in errors:
        out.append(row("error", error))
    out.append(rule())
    return out
