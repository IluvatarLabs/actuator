"""``actuator recipes``, ``actuator validate``, ``actuator env``, ``actuator eval``, and ``actuator kernel-opt``."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.cli._render import heading, render_validation, row, rule
from actuator.cli.commands.parser import EXIT_OK, EXIT_REFUSED, eval_cli_mod, record_refusal
from actuator.data import rows
from actuator.errors import ActuatorRefusal, plain_error, refusal_record


def list_catalog_entries(category: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    from actuator.recipes.catalog import list_catalog

    entries = list(list_catalog(category=category))
    cats = sorted({str(e.get("category", "")) for e in entries if e.get("category")})
    return entries, cats


def fetch_catalog_text(recipe_id: str) -> tuple[str, str]:
    from actuator.recipes.catalog import fetch_catalog

    return recipe_id, fetch_catalog(recipe_id, dest=None).read_text(encoding="utf-8")


def write_file(out: Path, text: str, *, overwrite: bool = False) -> None:
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w" if overwrite else "x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError:
        raise ActuatorRefusal(
            (
                f"--out already exists, not overwriting: {out}. Pass --overwrite to replace "
                "it, choose another --out path, or omit --out to print to stdout."
            )
        ) from None
    except OSError as exc:
        raise ActuatorRefusal(f"--out is not writable: {out}: {exc.strerror or exc}.") from exc


def is_mergekit(text: str) -> bool:
    import yaml

    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    return isinstance(parsed, dict) and "merge_method" in parsed


def cmd_recipes(args: Any) -> int:
    action = getattr(args, "recipes_action", None)
    category = getattr(args, "category", None)
    as_json = bool(getattr(args, "as_json", False))
    if action == "list" or (action is None and (category is not None or as_json)):
        entries, categories = list_catalog_entries(category)
        if as_json:
            print(
                json.dumps(
                    {"count": len(entries), "categories": categories, "recipes": entries}, indent=2
                )
            )
            return EXIT_OK
        print(
            (
                f"Production YAML recipes{f' (category: {category})' if category else ''} ("
                f"{len(entries)} total):"
            )
        )
        if not entries:
            print("  (none)")
            return EXIT_OK
        id_w = max(len(str(e.get("id", ""))) for e in entries)
        m_w = max(len(str(e.get("method", ""))) for e in entries)
        for e in entries:
            vram = e.get("min_vram_gb")
            print(
                (
                    f"  {e.get('id', '')!s:<{id_w}}  {e.get('method', '')!s:<{m_w}}  "
                    f"{f'{vram:>2} GB' if vram is not None else '  n/a'}  "
                    f"{e.get('title', e.get('model', ''))}"
                )
            )
        print("\nFetch any recipe: actuator recipes fetch <id> [--out my-recipe.yaml]")
        return EXIT_OK

    if action == "fetch":
        canonical_id, text = fetch_catalog_text(args.recipe_id)
        if args.out is None:
            print(text, end="" if text.endswith("\n") else "\n")
            return EXIT_OK
        out = Path(args.out)
        write_file(out, text, overwrite=bool(getattr(args, "overwrite", False)))
        print(f"  wrote {out} ({canonical_id})")
        if is_mergekit(text):
            print(
                (
                    f"  next: actuator validate {out}\n  then: actuator merge {out} --out DIR "
                    "[--data FILE]"
                )
            )
        else:
            print(f"  next: actuator run {out} --dry-run")
        return EXIT_OK

    from actuator.recipes import named as named_mod

    names = named_mod.available()
    print(
        (
            f"  named presets: actuator train --recipe NAME (or --NAME); {named_mod.DEFAULT} "
            "is the default"
        )
    )
    width = max(map(len, names))
    for name in names:
        keys = " ".join(f"{k}={named_mod.as_yaml(v)}" for k, v in named_mod.read(name).items())
        print(f"    {name:<{width}}  {named_mod.about(name)}  [{keys}]")
    print(
        (
            "  production catalog: actuator recipes list [--category "
            "sft|vision|preference|rl|distill|science|safety|compress|harness]"
        )
    )
    print("  fetch a recipe:     actuator recipes fetch <id> [--out recipe.yaml]")
    return EXIT_OK


def _validate_mergekit(
    parsed: Mapping[str, Any], path: Path, result: dict[str, Any] | None = None
) -> int:
    models = [
        str(e["model"])
        for e in (parsed.get("models") or ())
        if isinstance(e, Mapping) and e.get("model")
    ]
    for piece in parsed.get("slices") or ():
        if isinstance(piece, Mapping):
            models.extend(
                str(s["model"])
                for s in (piece.get("sources") or ())
                if isinstance(s, Mapping) and s.get("model")
            )
    if importlib.util.find_spec("mergekit") is not None:
        from actuator.doors import mergekit as door

        try:
            door._mergekit()[0].model_validate(dict(parsed))
        except (ValueError, RuntimeError) as exc:
            raise ActuatorRefusal(
                (
                    f"{path} is not a configuration mergekit can read: {exc}. Nothing was "
                    "checked further."
                )
            ) from None
        how = "read by mergekit"
    else:
        if not isinstance(parsed.get("merge_method"), str) or not models:
            raise ActuatorRefusal(
                (
                    f"{path}: a mergekit configuration names its merge_method and the models "
                    "it merges (under models: or slices:), and this one does not. Nothing "
                    "was checked further."
                )
            )
        how = "its shape checked (mergekit, the merge extra, is not installed here to read it)"
    base = parsed.get("base_model")
    named = list(dict.fromkeys([*models, *([str(base)] if base else [])]))
    missing = [
        m
        for m in named
        if m.startswith(("runs/", "./", "/", "~")) and not Path(m).expanduser().exists()
    ]
    if result is not None:
        warnings = (
            []
            if how == "read by mergekit"
            else [
                (
                    "mergekit (the merge extra) is not installed here, so only the "
                    "configuration's shape was checked"
                )
            ]
        )
        if missing:
            warnings.append(
                (
                    f"not on this computer yet: {', '.join(missing)} (export each run as a "
                    "merged model first: actuator export RUN --merged --out RUN/merged)"
                )
            )
        result.update(
            ok=True,
            valid=True,
            errors=[],
            warnings=warnings,
            summary={
                "model": str(base) if base else None,
                "method": parsed["merge_method"],
                "keys": sorted(map(str, parsed)),
                "models": named,
            },
            refused=None,
        )
        return EXIT_OK
    print(
        (
            f"  {path}: a mergekit configuration for actuator merge, {how}\n  method "
            f"{parsed['merge_method']}; models: {', '.join(named)}"
        )
    )
    if missing:
        print(
            (
                f"  not on this computer yet: {', '.join(missing)} (export each run as a "
                "merged model first: actuator export RUN --merged --out RUN/merged)"
            )
        )
    print(f"  next: actuator merge {path} --out DIR [--data FILE]")
    return EXIT_OK


def _validate_pipeline(
    parsed: Mapping[str, Any],
    path: Path,
    *,
    verbose: bool = False,
    result: dict[str, Any] | None = None,
) -> int:
    import yaml
    from actuator.recipes import compat, stages

    recipe = stages.load_pipeline_document(path)
    report = compat.validate_sequence(parsed, allow_hub=False)
    labels = [
        f"export:{st.get('runtime')}"
        if isinstance(st, Mapping) and st.get("kind") == "export"
        else str(st.get("kind") if isinstance(st, Mapping) else st)
        for st in (parsed.get("stages") or ())
    ]
    if result is not None:
        warnings = [
            f"[{i.state}] {i.block}: {i.message}"
            for i in report.issues
            if i.state != "incompatible"
        ]
        result["warnings"] = warnings
        if not report.ok:
            report.raise_if_incompatible()
        result.update(
            ok=True,
            valid=True,
            errors=[],
            warnings=warnings,
            summary={
                "model": recipe.model,
                "method": "pipeline",
                "stages": labels,
                "compatibility": report.state,
                "keys": sorted(map(str, parsed)),
            },
            refused=None,
        )
        return EXIT_OK
    print(
        (
            f"  {path}: pipeline recipe ({recipe.name or path.stem}), {len(labels)} "
            f"stage(s)\n  model: {recipe.model}\n  stages: {' -> '.join(labels)}\n  "
            f"compatibility: {report.state}"
        )
    )
    for issue in report.issues:
        print(f"  [{issue.state}] {issue.block}: {issue.message}")
        if issue.remedy:
            print(f"    remedy: {issue.remedy}")
    if verbose:
        print("\n  PARSED PIPELINE RECIPE\n" + yaml.safe_dump(dict(parsed), sort_keys=False))
    if not report.ok:
        try:
            report.raise_if_incompatible()
        except ActuatorRefusal as exc:
            record_refusal(exc)
        return EXIT_REFUSED
    print(f"  next: actuator run {path} --dry-run")
    return EXIT_OK


def pipeline_mde_line(pipeline: Any) -> str | None:
    from actuator.harness.qualify import estimate_mde

    enabled = tuple(pipeline.enabled_steps()) if hasattr(pipeline, "enabled_steps") else ()
    eval_step = next((s for s in enabled if s.kind == "eval_harness"), None)
    qualify_step = next((s for s in enabled if s.kind == "qualify"), None)
    if eval_step is None and qualify_step is None:
        return None
    k_eval = int(
        (eval_step.config.get("k_attempts") if eval_step else None)
        or (qualify_step.config.get("k_attempts") if qualify_step else None)
        or 3
    )
    test_frac = float((qualify_step.config.get("test_fraction") if qualify_step else None) or 0.2)
    n_test = None
    basis = "assumed 20-task test split (dataset not yet downloaded)"
    for step in (qualify_step, eval_step):
        if step is not None:
            raw_n = step.config.get("n_test") or step.config.get("expected_n")
            if (isinstance(raw_n, int)) and (raw_n > 0):
                n_test = raw_n
                basis = f"configured N_test={raw_n}"
                break
    if n_test is None and qualify_step is not None:
        ds = str(qualify_step.config.get("dataset") or "").strip().removeprefix("harbor:")
        if ds:
            ds_path = Path(ds).expanduser()
            if ds_path.is_dir():
                task_dirs = [
                    p for p in ds_path.iterdir() if p.is_dir() and not p.name.startswith(".")
                ]
                if task_dirs:
                    n_test = max(1, round(len(task_dirs) * test_frac))
                    basis = (
                        f"{len(task_dirs)} local tasks ({test_frac:.0%} test -> N_test="
                        f"{max(1, round(len(task_dirs) * test_frac))})"
                    )
    est = estimate_mde([], n_test=n_test if n_test is not None else 20, k_attempts=k_eval)
    return (
        f"pre-spend MDE ({basis}, k={est.k_attempts}): +/-{est.mde_95 * 100:.1f} pts at 95% "
        f"CI (recommended k={est.recommended_k}; {est.note})"
    )


def _render_pipeline_validation(
    pipeline: Any, *, report: Any = None, mde_line: str | None = None
) -> list[str]:
    from actuator.recipes.pipeline import coopt_plan_notes

    out = [
        rule(),
        "  Actuator — pipeline recipe validation (read-only, nothing was run)",
        rule(),
        row("recipe", getattr(pipeline, "source", "<pipeline>")),
        row("run id / seed", f"{pipeline.run.id}  ·  seed {pipeline.run.seed}"),
        row("model", getattr(pipeline, "model", None) or "-"),
    ]
    if getattr(pipeline, "harness", None):
        out.append(row("harness", pipeline.harness))
    out += [
        row("acl scope", getattr(pipeline, "acl_scope", "org")),
        row("deliver", pipeline.delivery_step().id),
        row("report", getattr(pipeline, "report", "runs/pipeline")),
        heading("  PIPELINE STEPS"),
    ]
    out.extend(
        row(f"  [{i}] {s.id}", f"{s.kind}{'' if s.enabled else ' [disabled]'}")
        for i, s in enumerate(pipeline.steps)
    )
    if mde_line:
        out += [heading("  PRE-SPEND POWER"), row("estimate", mde_line)]
    out.extend(row("co-optimization", note) for note in coopt_plan_notes(pipeline))
    warnings = list(getattr(report, "warnings", ()) or ()) if report is not None else []
    errors = list(getattr(report, "errors", ()) or ()) if report is not None else []
    ok = getattr(report, "ok", True) if report is not None else not errors
    out += [
        heading("  COMPATIBILITY & STATUS"),
        row("verdict", "valid" if ok and not errors else "invalid"),
    ]
    if not warnings and not errors:
        out.append(row("compat", "clean (0 incompatible, 0 degraded)"))
    out.extend(row("advisory", w) for w in warnings)
    out.extend(row("error", e) for e in errors)
    out.append(rule())
    return out


def _validate(args: Any, result: dict[str, Any] | None = None) -> int:
    import yaml
    from actuator.cli.commands.run import processor_note
    from actuator.recipes import stages
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline import refuse_incompatible, validate_document
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe

    recipe_path = Path(args.recipe)
    if not recipe_path.is_file():
        raise ActuatorRefusal(f"{recipe_path}: no such file. Give a path to a recipe YAML.")
    try:
        parsed = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"{recipe_path}: invalid YAML syntax: {exc}") from None
    if not isinstance(parsed, dict):
        raise ActuatorRefusal(f"{recipe_path}: recipe YAML must be a mapping at the top level.")
    if result is not None and getattr(args, "verbose", False):
        result["parsed"] = parsed
    if "merge_method" in parsed:
        return _validate_mergekit(parsed, recipe_path, result)
    if stages.is_stages_pipeline_document(parsed):
        return _validate_pipeline(
            parsed, recipe_path, verbose=bool(getattr(args, "verbose", False)), result=result
        )

    recipe = load_recipe_or_pipeline(recipe_path)
    if not isinstance(recipe, PipelineRecipe):
        refuse_incompatible(recipe)
    hw_refusal = hardware_recipe_refusal(recipe)
    if hw_refusal is not None:
        raise hw_refusal
    _, report = validate_document(recipe)
    ok = getattr(report, "ok", True) if report is not None else True
    is_pipe = isinstance(recipe, PipelineRecipe)
    notes = [] if is_pipe else (processor_note(recipe) if ok else [])
    if result is not None:
        errors = [str(e) for e in getattr(report, "errors", ())] or (
            [] if ok else ["Validation failed."]
        )
        refusal = None if ok else ActuatorRefusal(errors[0])
        result.update(
            ok=ok,
            valid=ok,
            errors=errors,
            warnings=[*(str(w) for w in getattr(report, "warnings", ())), *notes],
            summary={
                "model": recipe.model,
                "method": "pipeline" if is_pipe else recipe.transform.kind,
                **({"steps": [s.kind for s in recipe.steps]} if is_pipe else {}),
                "keys": sorted(map(str, parsed)),
            }
            if ok
            else None,
            refused=None if refusal is None else refusal_record(refusal),
        )
        if refusal is not None:
            record_refusal(refusal)
        return EXIT_OK if ok else EXIT_REFUSED
    lines = (
        _render_pipeline_validation(
            recipe, report=report, mde_line=pipeline_mde_line(recipe) if ok else None
        )
        if is_pipe
        else render_validation(recipe, report=report, notes=notes)
    )
    for line in lines:
        print(line)
    if getattr(args, "verbose", False):
        print("\n  PARSED RECIPE\n" + yaml.safe_dump(parsed, sort_keys=False))
    return EXIT_OK if ok else EXIT_REFUSED


def cmd_validate(args: Any) -> int:
    if not getattr(args, "as_json", False):
        return _validate(args)
    result: dict[str, Any] = dict.fromkeys(
        ("ok", "valid", "errors", "warnings", "summary", "refused")
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code = _validate(args, result)
    except Exception as exc:
        if not isinstance(exc, ActuatorRefusal) and plain_error(exc) is None:
            raise
        rec = refusal_record(exc)
        result.update(
            ok=False,
            valid=False,
            errors=[rec["message"]],
            warnings=result["warnings"] or [],
            summary=None,
            refused=rec,
        )
        record_refusal(exc)
        code = EXIT_REFUSED
    print(json.dumps(result, indent=2, default=str))
    return code


def cmd_eval(args: Any) -> int:
    return eval_cli_mod().run(args)


def cmd_kernel_opt(args: Any) -> int:
    from actuator.kernels.cli import run_kernel_opt_cli

    return run_kernel_opt_cli(args)


def cmd_env(args: Any) -> int:
    if getattr(args, "env_action", None) != "check":
        raise ActuatorRefusal(
            (
                "Usage: actuator env check <env-spec> [--data FILE] [--eval-data FILE] "
                "[--probes|--no-probes] [--max-tasks 8] [--json]"
            )
        )
    max_tasks = int(getattr(args, "max_tasks", 8))
    if max_tasks < 1:
        raise ActuatorRefusal(f"--max-tasks must be >= 1, got {max_tasks}.")

    def _load(raw_path: str | None, flag: str) -> list[Any] | None:
        if raw_path is None:
            return None
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"{flag}: {path} does not exist.")
        try:
            return list(rows.rows_as_trained(path, "grpo")[0])
        except rows.DataRefusal as exc:
            raise ActuatorRefusal(f"{flag}: {exc}") from None

    from actuator.recipes.pipeline import check_environment

    train_rows = _load(getattr(args, "data", None), "--data")
    eval_rows = _load(getattr(args, "eval_data", None), "--eval-data")
    report = check_environment(
        str(args.env_spec),
        tasks=train_rows,
        train_rows=train_rows,
        eval_rows=eval_rows,
        max_tasks=max_tasks,
        run_cheat_probes=bool(getattr(args, "probes", True)),
    )
    if getattr(args, "as_json", False):
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    elif not report.env_name:
        print(f"{args.env_spec}: {report.verdict}")
        for line in report.summary:
            print(f"  {line}")
    else:
        for line in report.plain_lines():
            print(line)
    return EXIT_OK if report.passed else EXIT_REFUSED
