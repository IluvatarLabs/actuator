"""Plain-text CLI formatting: plans, run accounts, refusals, and structured outlines."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.loading import holds_processor, loader_names
from actuator.audit import narrate
from actuator.audit.summary import delivered_gguf_files, is_gguf_adapter
from actuator.compress._gguf_contracts import read_gguf_base_manifest
from actuator.io.atomic import read_json
from actuator.recipes.gguf_header import inspect_gguf_shards
from actuator.recipes.pipeline.state import MODEL_KINDS

LABEL = 10
_ASKED = {
    "decision": "decision({bundle!r}).decide(TEXT)",
    "router": "router({bundle!r}).select(PROMPT)",
    "reward_head": "open_reward_head({bundle!r}).score(PROMPT, ANSWER)",
    "cartridge": "load_cartridge({bundle!r}).prepare_inputs_embeds(model, ids)",
}


def add_flags(target: Any, specs: Sequence[tuple[Any, ...]]) -> None:
    for names, help_text, *options in specs:
        flags = (names,) if isinstance(names, str) else names
        target.add_argument(*flags, help=help_text, **(options[0] if options else {}))


def labelled(label: str, lines: Sequence[str]) -> list[str]:
    return [f"{label if i == 0 else '':<{LABEL}}{line}" for i, line in enumerate(lines)]


def outline(document: Mapping[str, Any], *names: str, indent: str = "  ") -> list[str]:
    lines: list[str] = []
    for name in names or document:
        value = document.get(name)
        if isinstance(value, Mapping):
            value = outline(value, indent=f"{indent}  ") if any(value.values()) else None
        elif isinstance(value, (list, tuple)):
            value = [
                f"{indent}- "
                + (
                    ", ".join(f"{k}: {v}" for k, v in one.items())
                    if isinstance(one, Mapping) and one
                    else str(one)
                )
                for one in value
            ]
        label = f"{indent}{name.replace('_', ' ')}:"
        if isinstance(value, list) and value:
            lines += [label, *value]
        else:
            lines.append(f"{label} {'none' if value in (None, []) else value}")
    return lines


def show(document: Mapping[str, Any], *names: str, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(document, indent=2, default=str))
        return
    print("\n".join(outline(document, *names)))


def explain_plain(run_dir: str | Path) -> str:
    return f"actuator explain {run_dir} --plain   (how the run went, in plain words)"


def _gguf_adapter_base(document: Mapping[str, Any], model: str, run_dir: str | Path) -> str:
    """Resolve the actual ``.gguf`` base file path for a GGUF LoRA adapter's ``llama-cli`` hint."""
    run = Path(run_dir)
    for folder in (Path(model).parent, run / "export-adapter", run / "adapter", run):
        manifest = read_gguf_base_manifest(folder)
        if manifest is not None:
            for cand in (*manifest.base_gguf_paths, manifest.base_gguf_file or ""):
                if cand and str(cand).lower().endswith(".gguf"):
                    return str(cand)
    ran = document.get("run") or {}
    mod = document.get("model") or {}
    raw = str(ran.get("model") or mod.get("name") or "").strip()
    gguf_file = next(
        (
            v
            for v in (
                (document.get("export") or {}).get("base_gguf"),
                mod.get("gguf_file"),
                ran.get("gguf_file"),
                (document.get("recipe") or {}).get("gguf_file"),
            )
            if isinstance(v, str) and v.lower().endswith(".gguf")
        ),
        None,
    )
    if gguf_file:
        base_dir = Path(raw).expanduser() if raw else None
        return (
            str(base_dir / gguf_file)
            if base_dir and (base_dir / gguf_file).is_file()
            else gguf_file
        )
    if raw.lower().endswith(".gguf"):
        return raw
    candidate = Path(raw).expanduser() if raw else None
    if candidate and candidate.is_dir():
        ggufs = sorted(p for p in candidate.glob("*.gguf") if p.is_file())
        if ggufs:
            return str(ggufs[0])
    return "<base.gguf>"


def _next_commands(document: Mapping[str, Any], model: str, run_dir: str | Path) -> list[str]:
    ran = document.get("run") or {}
    kind = ran.get("transform")
    if kind == "embed":
        return [
            f"from sentence_transformers import SentenceTransformer; SentenceTransformer({model!r}).encode([...])"
        ]
    if kind == "rerank":
        return [
            f"from sentence_transformers import CrossEncoder; CrossEncoder({model!r}).predict([(query, doc)])"
        ]
    sealed = read_json(Path(model) / "bundle_manifest.json") or {}
    heads = {
        str(Path(model, head["path"])): head["kind"].removesuffix("_bundle")
        for head in sealed.get("specialist_bundles", ())
    } or {model: sealed.get("kind")}
    asked = [_ASKED[of].format(bundle=path) for path, of in heads.items() if of in _ASKED]
    if asked:
        return [f"import actuator; actuator.{each}" for each in asked]
    if model.lower().endswith(".gguf"):
        is_adapter = is_gguf_adapter(document.get("export") or {}, model)
        if not is_adapter and Path(model).is_file():
            try:
                is_adapter = inspect_gguf_shards([Path(model)]).kv("general.type") == "adapter"
            except (OSError, ValueError):
                is_adapter = False
        if not is_adapter:
            return [f"llama-cli -m {model!r}   (or llama-server -m)"]
        base = _gguf_adapter_base(document, model, run_dir)
        loads = f"llama-cli -m {base!r} --lora {model!r}   (or llama-server --lora)"
    else:
        images = holds_processor(model)
        loader, encoder = loader_names(kind, images=images)
        beside = f", with {encoder}.from_pretrained({model!r})" if images else ""
        loads = f"{loader}.from_pretrained({model!r}) loads it{beside}"
    if kind == "reward":
        return [
            f"actuator train PROMPTS --reward rm:{model}   "
            "(PROMPTS: a file of prompts; your model scores the answers written to them)",
            loads,
        ]
    return [f"actuator chat {run_dir}", loads]


def _training_notes(training: Mapping[str, Any], *, typed_flags: bool) -> list[str]:
    notes: list[str] = []
    shortened = training.get("pairs_shortened")
    dropped = training.get("pairs_dropped")
    if shortened is not None and dropped is not None and (shortened or dropped):
        length = "--max-length" if typed_flags else "training.max_length"
        notes.append(
            f"{shortened} of your pairs had an answer shortened to fit the length ({length}), and "
            f"{dropped} {'was' if dropped == 1 else 'were'} left out because the prompt alone fills it."
        )
    unscored = training.get("answers_unscored")
    if unscored:
        by = ", ".join(
            f"{c} {k}" for k, c in sorted((training.get("unscored_causes") or {}).items())
        )
        notes.append(
            f"{unscored} of the {training['answers']} answers played in training "
            f"{'was' if unscored == 1 else 'were'} not scored because their task failed in its "
            f"container or verifier ({by}), so they trained nothing; training's output names each "
            "(the run's training.log, or the terminal with -v)."
        )
    return notes


def render_account(
    document: Mapping[str, Any],
    run_dir: str | Path,
    *,
    typed_flags: bool,
    recipe: str | None = None,
) -> list[str]:
    """Render the plain-text end-of-run account."""
    gate = document.get("ship_gate") or {}
    export = document.get("export") or {}
    training = document.get("training") or {}
    ran = training.get("steps")
    planned = training.get("max_steps")
    early: list[str] = []
    if ran is not None and planned is not None and ran < planned:
        note = (training.get("stopped") or {}).get("note")
        early.append(
            f"Training ended early, at step {ran} of {planned}." + (f" {note}" if note else "")
        )
    result = [*early, *narrate.plain_account_result(document, run_dir)]
    judged = narrate.plain_judged_note(document)
    if judged:
        result.append(judged)
    baselines = [s for s in document.get("flow") or () if s.get("name") == "baseline"]
    if any(stage.get("status") == "cached" for stage in baselines):
        again = (
            "--no-cache"
            if not typed_flags and recipe is None
            else f"actuator run {Path(run_dir) / 'recipe.yaml'} --no-cache --out <dir>"
        )
        result.append(
            "The original model's scores were reused from an earlier run with the same settings; "
            f"{again} measures it again."
        )
    lines = labelled("Result", result)
    canary = narrate.plain_canary(document)
    if canary:
        lines += labelled("Canary", [canary])
    for note in _training_notes(training, typed_flags=typed_flags):
        lines += labelled("Note", [note])
    saved = str(export["path"]) if export.get("performed") and export.get("path") else None
    other = "delivery_step" in export and export.get("mode") not in (
        *MODEL_KINDS,
        "bundle",
        "model",
    )
    ggufs = [] if other else delivered_gguf_files(export)
    model = None if other else (ggufs[0] if ggufs else saved)
    if ggufs:
        is_adp = "adapter" in (export.get("formats") or ()) or (
            saved is not None and Path(saved).name == "export-adapter"
        )
        note = "LoRA adapter" if is_adp else "16-bit weights"
        keep = bool(saved and saved not in ggufs and export.get("mode") != "gguf")
        extra = [f"{saved} ({note})"] if keep else []
        lines += labelled("Saved", [*(f"{p} (your model)" for p in ggufs), *extra])
    elif saved:
        lines += labelled("Saved", [saved if other else f"{saved} (your model)"])
        note = str(export.get("note") or "").strip()
        if export.get("formats") == ["adapter"] and "export --merged" in note:
            lines += labelled("Note", [note])
    elif export.get("refused"):
        lines += labelled("Saved", [f"no model: {export['refused']}"])
    else:
        kept = narrate.kept_path(document)
        if kept:
            lines += labelled(
                "Kept", [f"{kept} (your model; actuator export exports it with --export-anyway)"]
            )
    if any(check.get("verdict") == "regressed" for check in gate.get("checks") or ()):
        fewer = (
            "(--steps), a lower learning rate (--learning-rate), more examples or another model (--model)"
            if typed_flags
            else f"(budget.steps) or a lower learning rate (training.learning_rate) in "
            f"{recipe or 'the recipe'}, more examples or another model"
        )
        lines += labelled("Try", [f"again with fewer steps {fewer}"])
    commands = _next_commands(document, model, run_dir) if model else []
    return lines + labelled("Next", [*commands, explain_plain(run_dir)])


def render_refusal(exc: BaseException, *, verbose: bool = False) -> list[str]:
    kind = type(exc).__name__
    return [
        f"error: {exc}",
        *([f"  ({kind})"] if verbose and kind != "RecipeValidationError" else []),
    ]
