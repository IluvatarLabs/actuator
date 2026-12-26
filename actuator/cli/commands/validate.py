"""``actuator recipes``, ``validate`` and ``env check``: inspect recipes and RL environments."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

from actuator.cli.commands import EXIT_OK, EXIT_REFUSED, read_recipe, record_refusal
from actuator.cli.commands.doctor import processor_note
from actuator.data import rows
from actuator.doors import mergekit
from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.recipes import named
from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.pipeline import (
    check_environment,
    coopt_plan_notes,
    counted,
    validate_document,
)
from actuator.recipes.planner import validate_recipe_mapping
from actuator.recipes.planner.plan import _validation_result
from actuator.recipes.schema import load_recipe_or_pipeline
from actuator.recipes.stages import (
    PipelineRecipe,
    is_pipeline_document,
    is_stages_pipeline_document,
)
from actuator.recipes.train import complete


def is_mergekit(document: Mapping[str, Any]) -> bool:
    return "merge_method" in document


def _list_catalog(category: str | None, as_json: bool) -> None:
    found = list(list_catalog(category=category))
    if as_json:
        categories = sorted({e["category"] for e in found if e.get("category")})
        print(
            json.dumps({"count": len(found), "categories": categories, "recipes": found}, indent=2)
        )
        return
    of = f" (category: {category})" if category else ""
    print(f"Production YAML recipes{of} ({len(found)} total):")
    if not found:
        print("  (none)")
        return
    wide = max(len(str(e.get("id", ""))) for e in found)
    tall = max(len(str(e.get("method", ""))) for e in found)
    for entry in found:
        vram = entry.get("min_vram_gb")
        needs = "  n/a" if vram is None else f"{vram:>2} GB"
        title = entry.get("title", entry.get("model", ""))
        print(f"  {entry['id']:<{wide}}  {entry.get('method', '')!s:<{tall}}  {needs}  {title}")
    print("\nFetch any recipe: actuator recipes fetch <id> [--out my-recipe.yaml]")


def cmd_recipes(args: Any) -> int:
    if args.recipes_action == "fetch":
        text = fetch_catalog(args.recipe_id).read_text(encoding="utf-8")
        if args.out is None:
            print(text, end="" if text.endswith("\n") else "\n")
            return EXIT_OK
        out = Path(args.out)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            raise ActuatorRefusal(
                f"--out already exists, not overwriting: {out}. Pass --overwrite to replace it, "
                "choose another --out path, or omit --out to print to stdout."
            ) from None
        except OSError as exc:
            raise ActuatorRefusal(f"--out is not writable: {out}: {exc.strerror or exc}.") from exc
        print(f"  wrote {out} ({args.recipe_id})")
        if is_mergekit(read_recipe(out, strict=False)):
            print(
                f"  next: actuator validate {out}\n  then: actuator merge {out} --out DIR [--data FILE]"
            )
        else:
            print(f"  next: actuator run {out} --dry-run")
        return EXIT_OK
    if args.recipes_action == "list" or args.category is not None or args.as_json:
        _list_catalog(args.category, args.as_json)
        return EXIT_OK
    names = named.available()
    print(
        f"  named presets: actuator train --recipe NAME (or --NAME); {named.DEFAULT} is the default"
    )
    wide = max(map(len, names))
    for name in names:
        keys = " ".join(f"{k}={json.dumps(v)}" for k, v in named.read(name).items())
        print(f"    {name:<{wide}}  {named.about(name)}  [{keys}]")
    print(
        "  production catalog: actuator recipes list "
        "[--category sft|vision|preference|rl|distill|science|safety|compress|harness]\n"
        "  fetch a recipe:     actuator recipes fetch <id> [--out recipe.yaml]"
    )
    return EXIT_OK


def _check_mergekit(document: dict[str, Any], path: Path) -> dict[str, Any]:
    listed = [document, *(d for d in document.get("slices") or () if isinstance(d, Mapping))]
    parts = [p for d in listed for key in ("models", "sources") for p in d.get(key) or ()]
    named_models = [p.get("model") for p in parts if isinstance(p, Mapping)]
    base = document.get("base_model")
    models = list(dict.fromkeys(str(n) for n in [*named_models, base] if n))
    warnings: list[str] = []
    if find_spec("mergekit") is not None:
        try:
            mergekit._mergekit()[0].model_validate(document)
        except (ValueError, RuntimeError) as exc:
            raise ActuatorRefusal(f"{path}: mergekit cannot read it: {exc}.") from None
    elif not isinstance(document["merge_method"], str) or not models:
        raise ActuatorRefusal(
            f"{path}: a mergekit configuration names its merge_method and the models it merges "
            "(under models: or slices:), and this one does not."
        )
    else:
        warnings.append(
            "mergekit (the merge extra) is not installed here, so only the configuration's shape was checked"
        )
    missing = [
        n
        for n in models
        if n.startswith(("runs/", "./", "/", "~")) and not Path(n).expanduser().exists()
    ]
    if missing:
        warnings.append(
            f"not on this computer yet: {', '.join(missing)} (export each run as a merged model "
            "first: actuator export RUN --merged --out RUN/merged)"
        )
    return {
        "warnings": warnings,
        "summary": {
            "model": str(base) if base else None,
            "method": document["merge_method"],
            "keys": sorted(map(str, document)),
            "models": models,
        },
    }


def pipeline_mde_line(recipe: Any) -> str | None:
    from actuator.harness.qualify import estimate_mde

    steps = {step.kind: step for step in reversed(recipe.enabled_steps())}
    judges = [steps[k] for k in ("eval_harness", "qualify") if k in steps]
    if not judges:
        return None
    attempts = next(
        (step.config["k_attempts"] for step in judges if step.config.get("k_attempts")), 3
    )
    count = None
    for step in reversed(judges):
        candidate = step.config.get("n_test") or step.config.get("expected_n")
        if type(candidate) is int and candidate > 0:
            count = candidate
            break
    basis = f"configured N_test={count}"
    if count is None:
        count = 20
        basis = "assumed 20-task test split (dataset not yet downloaded)"
        if "qualify" in steps:
            ds = str(steps["qualify"].config.get("dataset") or "").strip().removeprefix("harbor:")
            folder = Path(ds).expanduser()
            tasks = (
                sum(t.is_dir() and not t.name.startswith(".") for t in folder.iterdir())
                if ds and folder.is_dir()
                else 0
            )
            if tasks:
                share = float(steps["qualify"].config.get("test_fraction") or 0.2)
                count = max(1, round(tasks * share))
                basis = f"{tasks} local tasks ({share:.0%} test -> N_test={count})"
    found = estimate_mde([], n_test=count, k_attempts=int(attempts))
    return (
        f"pre-spend MDE ({basis}, k={found.k_attempts}): +/-{found.mde_95 * 100:.1f} pts at 95% CI "
        f"(recommended k={found.recommended_k}; {found.note})"
    )


def _told(issue: Mapping[str, Any]) -> str:
    return f"{issue['message']} {issue.get('remedy') or ''}".strip()


def _account(path: Path, result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    then = f"actuator run {path} --dry-run"
    table: list[tuple[str, Any]] = [("recipe", path), ("model", summary["model"] or "-")]
    if "models" in summary:
        table += [("merge method", summary["method"]), ("models", ", ".join(summary["models"]))]
        then = f"actuator merge {path} --out DIR [--data FILE]"
    elif result["stages"]:
        table.append(("stages", " -> ".join(summary["stages"])))
    else:
        recipe = load_recipe_or_pipeline(path)
        if isinstance(recipe, PipelineRecipe):
            table += [
                ("run id / seed", f"{recipe.run.id}  ·  seed {recipe.run.seed}"),
                ("harness", recipe.harness),
                ("acl scope", recipe.acl_scope),
                ("deliver", recipe.delivery_step().id),
                ("report", recipe.report),
                *(
                    (f"step {at}: {s.id}", s.kind + " [disabled]" * (not s.enabled))
                    for at, s in enumerate(recipe.steps)
                ),
                ("estimate", pipeline_mde_line(recipe)),
                *(("co-optimization", note) for note in coopt_plan_notes(recipe)),
            ]
        else:
            recipe = counted(complete(recipe))
            t = recipe.transform
            epochs = recipe.budget and recipe.budget.epochs and f"{recipe.budget.epochs} epoch(s)"
            budget = epochs or "auto"
            if recipe.budget is not None and recipe.budget.steps:
                passes = (
                    f" ({epochs}, counted for one process; --gpus N takes fewer)" if epochs else ""
                )
                budget = f"{recipe.budget.steps} optimizer steps{passes}"
            ctrl = recipe.control_config()
            hooks = [n for n in ("safety", "preserve", "adaptive_kl") if getattr(ctrl, n)]
            table += [
                (
                    "transform",
                    f"{t.kind} on {t.environment or t.dataset or '-'} via engine={recipe.trainer_settings.engine}",
                ),
                ("budget / seed", f"{budget}  ·  seed {recipe.run.seed}"),
                ("report", recipe.report),
                ("eval mode", recipe.eval.mode),
                ("export mode", recipe.saved_as),
                (
                    "ship-gate",
                    "strict (blocks export on regression)"
                    if recipe.eval.strict_gate
                    else "advisory",
                ),
                ("canary", recipe.eval.canary and "enabled (general-capability forgetting check)"),
                ("judge", recipe.eval.judge),
                *(
                    (f"check {at}: {c.probe}", c.setpoint.text)
                    for at, c in enumerate(recipe.eval.checks or ())
                ),
                ("ml-native hooks", ", ".join(hooks) or "none (omitted)"),
            ]
    found = [(i["state"], _told(i)) for i in result["issues"]]
    degraded = sum(level == "degraded" for level, _ in found)
    counts = f"0 incompatible, {degraded} degraded"
    table += [("compat", counts if degraded else f"clean ({counts})"), *found]
    told = " ".join(text for _, text in found)
    table += [("warning", text) for text in result["warnings"] if text not in told]
    lines = [f"  {name:<28} {value}" for name, value in (*table, ("next", then)) if value]
    return "\n".join(["Valid (read-only, nothing was run):", *lines])


def _checked(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    if is_mergekit(document):
        return (
            _validation_result(ok=True)
            | {"compat_state": "compatible"}
            | _check_mergekit(document, path)
        )
    result = validate_recipe_mapping(
        document,
        source_label=str(path),
        raw_yaml=path.read_text(encoding="utf-8"),
        extra_warnings_fn=processor_note,
    )
    if not (is_pipeline_document(document) or is_stages_pipeline_document(document)):
        return result
    try:
        _, report = validate_document(load_recipe_or_pipeline(path))
    except ActuatorRefusal as exc:
        refused = refusal_record(exc)
        if result["ok"]:
            found = (refused["facts"] or {}).get("findings") or []
            result["issues"] = [i for i in result["issues"] if i["state"] != "compatible"] + found
            result["errors"] = [f["message"] for f in found] or [refused["message"]]
        return result | {
            "ok": False,
            "valid": False,
            "compat_state": "incompatible",
            "refused": refused,
        }
    if not result["ok"]:
        told = [_told(i) for i in result["issues"] if i["message"] in result["errors"]]
        result["refused"]["message"] = "\n".join(dict.fromkeys(told or result["errors"]))
    known = [i["message"] for i in result["issues"]]
    result["warnings"] = [
        *result["warnings"],
        *(t for t in report.warnings if not any(s in t for s in known)),
    ]
    return result


def cmd_validate(args: Any) -> int:
    path = Path(args.recipe)
    parsed: dict[str, Any] = {}
    refused: dict[str, Any] | None = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            document = read_recipe(path)
            parsed = {"parsed": document} if args.verbose else {}
            result = _checked(path, document)
        if not result["ok"]:
            refused = {"code": "refused", "message": "\n".join(result["errors"])} | (
                result["refused"] or {}
            )
    except Exception as exc:
        if not isinstance(exc, ActuatorRefusal) and plain_error(exc) is None:
            raise
        refused = refusal_record(exc)
        result = _validation_result(ok=False, errors=[refused["message"]], refused=refused)
    if args.as_json:
        print(json.dumps(result | parsed, indent=2, default=str))
    elif refused is None:
        print(_account(path, result))
        if args.verbose:
            print(f"\n  PARSED RECIPE\n{yaml.safe_dump(document, sort_keys=False)}")
    if refused is None:
        return EXIT_OK
    refusal = ActuatorRefusal(
        refused["message"],
        code=refused["code"],
        facts=refused.get("facts") or (),
        remedies=refused.get("remedies") or (),
    )
    if not args.as_json:
        raise refusal
    record_refusal(refusal)
    return EXIT_REFUSED


def _tasks(path: str | None, flag: str) -> list[Any] | None:
    if path is None:
        return None
    target = Path(path).expanduser()
    if not target.is_file():
        raise ActuatorRefusal(f"{flag}: {path} does not exist. Give a file of task rows.")
    try:
        return list(rows.rows_as_trained(target, "grpo")[0])
    except rows.DataRefusal as exc:
        raise ActuatorRefusal(f"{flag}: {exc}") from None


def cmd_env(args: Any) -> int:
    if args.env_action != "check":
        raise ActuatorRefusal(
            "Usage: actuator env check <env-spec> [--data FILE] [--eval-data FILE] "
            "[--probes|--no-probes] [--max-tasks 8] [--json]"
        )
    if args.max_tasks < 1:
        raise ActuatorRefusal(f"--max-tasks must be >= 1, got {args.max_tasks}.")
    train = _tasks(args.data, "--data")
    found = check_environment(
        args.env_spec,
        tasks=train,
        train_rows=train,
        eval_rows=_tasks(args.eval_data, "--eval-data"),
        max_tasks=args.max_tasks,
        run_cheat_probes=args.probes,
    )
    if args.as_json:
        print(json.dumps(found.to_dict(), indent=2, sort_keys=True))
    elif found.env_name:
        print("\n".join(found.plain_lines()))
    else:
        print("\n".join([f"{args.env_spec}: {found.verdict}", *(f"  {s}" for s in found.summary)]))
    return EXIT_OK if found.passed else EXIT_REFUSED
