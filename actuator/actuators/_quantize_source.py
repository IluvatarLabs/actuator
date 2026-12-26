"""Where a model to export comes from: a run's kept folders and their receipt, a Hub id, an adapter
to merge; plus the checks each format makes on it and the names Ollama takes."""

from __future__ import annotations

import contextlib
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators._calibration import CALIBRATION_ROWS as CALIBRATION_ROWS
from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot
from actuator.recipes.schema import ApplianceRecipe, hub_source, load_recipe_or_pipeline
from actuator.actuators.export import ExportRefused, inspect_artifact
from actuator.errors import ActuatorRefusal, install_command
from actuator.io.checkpoints import read_safetensors_header
from actuator.recipes.gguf_header import split_revision
from actuator.recipes.traits import _is_offline as _env_offline
from actuator.recipes.traits import _read_json_dict

_HUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_HUB_REVISION = re.compile(r"[A-Za-z0-9._/-]+")
_SCORED_EXPORT = "export-native.scoring"
_KEPT = (
    ("export-native", False),
    ("export-adapter", False),
    (_SCORED_EXPORT, True),
    ("adapter", True),
    ("model", False),
)
_OLLAMA_NAME = re.compile(
    r"(?:(?:(?:[A-Za-z]+://)?[A-Za-z0-9_][A-Za-z0-9_.:\-]{0,349}/)?[A-Za-z0-9_][A-Za-z0-9_\-]{0,79}/)?"
    r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,79}(?::[A-Za-z0-9_][A-Za-z0-9_.\-]{0,79})?"
)


def _jdict(path: Path) -> dict[str, Any]:
    return _read_json_dict(path) or {}


def _receipt(run: Path | None) -> dict[str, Any]:
    if run is None or not (run / "receipt.json").is_file():
        return {}
    from actuator.audit.receipt import read_receipt

    return read_receipt(run)


def _holds_model(folder: Path) -> bool:
    return (folder / "config.json").is_file() or (folder / "adapter_config.json").is_file()


def is_adapter(model_dir: str | Path) -> bool:
    folder = Path(model_dir)
    return (folder / "adapter_config.json").is_file() and not (folder / "config.json").is_file()


def _exported(run: Path) -> dict[str, Any]:
    return _jdict(run / "receipt.json").get("export") or {}


def kept_model(run_dir: str | Path) -> tuple[Path, bool] | None:
    """The model a run kept, and whether its gate held it back."""
    run = Path(run_dir)
    exp = _exported(run)
    named = ([(exp.get("path"), False)] if exp.get("performed") else []) + (
        [((exp.get("kept") or {}).get("path"), True)] if exp.get("blocked") else []
    )
    found = ((run / Path(str(p)).name, held) for p, held in (*named, *_KEPT) if p)
    return next(((f, h) for f, h in found if _holds_model(f)), None)


def select_run_adapter(run_dir: str | Path) -> Path | None:
    """The LoRA adapter folder a run kept, whichever of its records names it."""
    run = Path(run_dir).expanduser().absolute()
    exp = _exported(run)
    retained = (exp.get("retained_artifacts") or {}).items()
    paths = (
        exp.get("adapter_path"),
        *(r.get("path") or k for k, r in retained if r.get("kind") == "adapter"),
        exp.get("path"),
        (exp.get("kept") or {}).get("path"),
        "export-adapter",
        "adapter",
    )
    return next(filter(is_adapter, (run / Path(str(p)).name for p in paths if p)), None)


def _conversion_blocked(folder: Path) -> bool:
    """Whether a conversion's checks hold its model back; missing or unreadable checks do."""
    gates = _jdict(folder / "gates.json")
    if gates.get("blocked") != []:
        return True
    for key, name in (("chat_check", "chat_check.json"), ("niah", "niah_report.json")):
        entry = gates.get(key)
        report = folder / name
        if entry in (None, "skipped") and not report.is_file():
            continue
        refused = isinstance(entry, Mapping) and entry.get("blocks_export") is True
        if refused or _jdict(report).get("blocks_export") is not False:
            return True
    against = folder / "against-1"
    if not (against / "receipt.json").is_file():
        return gates.get("judge") not in (None, "skipped")
    from actuator.doors import verdict_blocks

    return verdict_blocks(against)


def _is_conversion(folder: Path) -> bool:
    return (folder / "convert_manifest.json").is_file() or (folder / "gates.json").is_file()


def held_back_by(path: str | Path) -> Path | None:
    """The run or conversion ``path`` lies in, when its gate blocked the export."""
    for folder in Path(path).expanduser().absolute().parents:
        if (folder / "receipt.json").is_file():
            return folder if _exported(folder).get("blocked") else None
        if _is_conversion(folder):
            return folder if _conversion_blocked(folder) else None
    return None


def refuse_held(run: Path, model: Path, *, export_anyway: bool) -> None:
    if not export_anyway:
        raise ActuatorRefusal(
            f"Export of {model} from {run} is blocked; pass --export-anyway to override."
        )


def _retained_artifact_record(
    run: Path, cand: Path, exp: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """What a receipt's ``export`` records about ``cand``: its digest and whether it was held."""
    inside = cand.relative_to(run).as_posix() if cand.is_relative_to(run) else None
    direct = cand.parent == run
    for key, record in (exp.get("retained_artifacts") or {}).items():
        at = Path(str(record.get("path") or key)).expanduser()
        if key == inside or at.absolute() == cand:
            return record
        if direct and "/" not in key and cand.name in (key, at.name):
            return record
    if not direct:
        return None
    kept = exp.get("kept") or {}
    blocked = bool(exp.get("blocked"))
    named = (
        (exp.get("adapter_path"), exp.get("adapter_digest"), blocked),
        (exp.get("merged_path"), exp.get("merged_digest"), blocked),
        (exp.get("scored_artifact"), exp.get("scored_artifact_sha256"), blocked),
        (kept.get("path"), kept.get("digest"), True),
        (exp.get("path"), exp.get("digest"), blocked),
    )
    for path, digest, held in named:
        if path and Path(str(path)).name == cand.name and digest:
            return {"path": str(path), "sha256": digest, "digest": digest, "held": held}
    return None


def _verified(
    run: Path, cand: Path, record: Mapping[str, Any], *, kind: str, held: bool, export_anyway: bool
) -> tuple[Path, Path, bool]:
    """``(run, cand, held)`` once ``cand`` still has the digest the run's receipt recorded."""
    held = held or bool(record.get("held") or record.get("blocked"))
    if held:
        refuse_held(run, cand, export_anyway=export_anyway)
    try:
        found = inspect_artifact(cand).digest
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{cand} cannot be identified ({exc}).") from exc
    recorded = record.get("sha256") or record.get("digest")
    if recorded != found:
        raise ActuatorRefusal(
            f"{cand} identity {found} mismatches {run}'s receipt ({recorded or f'no {kind} digest'})."
        )
    return run, cand, held


def run_export_with_state(
    path: str | Path, *, export_anyway: bool = False
) -> tuple[Path, Path, bool] | None:
    """``(run, whole model, held)`` for a run or the whole model in it, checked against its receipt."""
    given = Path(path).expanduser().absolute()
    whole = ("export-native", _SCORED_EXPORT)
    if (given / "receipt.json").is_file():
        run = given
        model = next((run / name for name in whole if (run / name).is_dir()), None)
        if model is None:
            raise ActuatorRefusal(f"{run} holds no export-native.")
    elif given.name in whole and (given.parent / "receipt.json").is_file():
        run = given.parent
        model = given
    else:
        return None
    exp = _receipt(run).get("export") or {}
    rec = _retained_artifact_record(run, model, exp) or {}
    held = model.name == _SCORED_EXPORT or bool(exp.get("blocked"))
    return _verified(run, model, rec, kind="export", held=held, export_anyway=export_anyway)


def run_adapter(path: str | Path, *, export_anyway: bool = False) -> tuple[Path, Path, bool] | None:
    """``(run, adapter, held)`` for an adapter a run kept, checked against its receipt."""
    folder = Path(path).expanduser().absolute()
    if not is_adapter(folder):
        return None
    run = folder.parent
    recorded = (run / "receipt.json").is_file()
    exp = _receipt(run).get("export") or {}
    record = _retained_artifact_record(run, folder, exp)
    kept = kept_model(run) if recorded else None
    if record is None and (kept is None or kept[0] != folder):
        blocker = held_back_by(folder)
        if blocker is None:
            return None
        refuse_held(blocker, folder, export_anyway=export_anyway)
        if recorded and folder.name in ("export-adapter", "adapter"):
            raise ActuatorRefusal(f"{folder} has no verified digest in {run}'s receipt.")
        return blocker, folder, True
    held = bool(exp.get("blocked"))
    return _verified(
        run, folder, record or {}, kind="adapter", held=held, export_anyway=export_anyway
    )


def verify_delivered(path: Path, *, export_anyway: bool) -> None:
    """Verify ``path`` against its run receipt and refuse held-back exports unless overridden."""
    target = path.expanduser().absolute()
    how = {"export_anyway": export_anyway}
    if run_adapter(target, **how) or run_export_with_state(target, **how):
        return
    parents = target.parents[: 2 if target.is_file() else 1]
    home = next((f for f in parents if (f / "receipt.json").is_file()), None)
    if home:
        if is_adapter(target):
            raise ActuatorRefusal(f"{home}'s receipt records no digest for {target.name}.")
        exp = _receipt(home).get("export") or {}
        record = _retained_artifact_record(home, target, exp)
        if record:
            _verified(home, target, record, kind="export", held=bool(exp.get("blocked")), **how)
            return
    held = held_back_by(target)
    if held:
        refuse_held(held, target, **how)


def is_hub_repo_id(artifact: str | Path) -> bool:
    raw = str(artifact).strip()
    repo, rev = split_revision(raw)
    if not _HUB_REPO.fullmatch(repo) or repo.startswith("runs/"):
        return False
    if raw.lower().endswith(".gguf") or Path(raw).expanduser().exists():
        return False
    return rev is None or bool(
        _HUB_REVISION.fullmatch(rev) and rev.strip("/") == rev and ".." not in rev.split("/")
    )


def _unwrap_local_model_dir(
    model_dir: str | Path, *, export_anyway: bool = False, require_kept: bool = True
) -> Path:
    """The model folder itself, or the one the run or conversion in it kept."""
    folder = Path(model_dir).expanduser()
    if not folder.is_dir():
        return Path(model_dir)
    converted = _is_conversion(folder)
    if _holds_model(folder) or not (converted or (folder / "receipt.json").is_file()):
        blocker = held_back_by(folder)
        if blocker is not None:
            refuse_held(blocker, folder, export_anyway=export_anyway)
        return folder
    found = kept_model(folder)
    if found is None:
        if require_kept:
            raise ActuatorRefusal(
                f"The {'conversion' if converted else 'run'} in {folder} kept no model."
            )
        return folder
    if found[1] or (converted and _conversion_blocked(folder)):
        refuse_held(folder, found[0], export_anyway=export_anyway)
    return found[0]


def resolve_model_source(artifact: str | Path, *, export_anyway: bool = False) -> Path:
    """A local model, run or conversion, or a Hub id fetched as a model folder."""
    raw = str(artifact).strip()
    local = Path(raw).expanduser()
    if local.exists():
        return _unwrap_local_model_dir(local, export_anyway=export_anyway, require_kept=False)
    if not is_hub_repo_id(raw):
        return Path(artifact)
    if importlib.util.find_spec("huggingface_hub") is None:
        raise ActuatorRefusal(
            f"{raw} needs huggingface_hub: {install_command('trl')}.", code="engine_missing"
        )
    offline = _env_offline()
    try:
        try:
            return pinned_snapshot(raw, (*HF_WEIGHTS, "adapter_model.*"), offline=offline)
        except ActuatorRefusal as none:
            with contextlib.suppress(ActuatorRefusal):
                return pinned_snapshot(raw, ("*.gguf",), offline=offline)
            raise none from None
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"{'Offline cache miss' if offline else 'Hub download failed'} for {raw}: {exc}.",
            code="offline_missing" if offline else "refused",
        ) from exc


def merges_here() -> bool:
    from actuator import engine

    return engine.unavailable("trl") is None or engine.unavailable("mlx") is None


def _run_recipe(run: Path) -> Any | None:
    """The recipe a run trained by; None for a pipeline run, which its receipt describes."""
    source = (_receipt(run).get("run") or {}).get("source")
    files = [run / "recipe.yaml", *([Path(str(source))] if source else [])]
    found = next((f for f in files if f.is_file()), None)
    recipe = None if found is None else load_recipe_or_pipeline(found)
    return recipe if isinstance(recipe, ApplianceRecipe) else None


def _pinned_adapter_model(
    run: Path | None, adapter: Path, load_model: str, *, recipe: Any = None
) -> str:
    """``load_model`` at the revision the adapter was trained on, as far as anything recorded it."""
    from actuator.recipes.pipeline.types import base_refs, is_pinned

    if is_pinned(load_model):
        return load_model
    asked = {"provenance": {"original_sources": getattr(recipe, "original_sources", None)}}
    receipt = _jdict(run / "receipt.json") if run is not None else {}
    source, revision = hub_source(load_model)
    named = [ref for ref in base_refs(adapter, asked, receipt) if hub_source(ref)[0] == source]
    return next(filter(is_pinned, named), None) or (
        load_model if revision else next((r for r in named if hub_source(r)[1]), load_model)
    )


def _original_load(run: Path | None, adapter: Path, recipe: Any = None) -> dict[str, Any] | None:
    """How the model an adapter was trained on was loaded: by the run's recipe, else its receipt."""
    if recipe is None and run is not None:
        recipe = _run_recipe(run)
    if recipe is not None:
        from actuator.adapters.trl.appliance import synced_to_vllm, template_source

        load = {
            "model": recipe.model,
            "tokenizer": recipe.tokenizer,
            "dtype": recipe.trainer_settings.dtype,
            "model_args": dict(recipe.model_args),
            "chat_template": template_source(recipe),
            "kind": recipe.transform.kind,
            "vllm": synced_to_vllm(recipe),
        }
    else:
        from actuator.adapters.inference.transformers import adapter_base, named
        from actuator.recipes.pipeline.types import started_from

        base = adapter_base(str(adapter))
        if base is None:
            return None
        receipt = _receipt(run)
        training = receipt.get("training") or {}
        task = str(_jdict(adapter / "adapter_config.json").get("task_type") or "").upper()
        load = {
            **started_from(adapter, receipt),
            "model": named(base),
            "dtype": (training.get("precision") or {}).get("dtype") or training.get("dtype"),
            "kind": (receipt.get("run") or {}).get("transform")
            or ("reward" if task == "SEQ_CLS" else None),
            "vllm": False,
        }
    load["model"] = _pinned_adapter_model(run, adapter, str(load["model"]), recipe=recipe)
    return load


def adapter_load(adapter: str | Path) -> dict[str, Any] | None:
    """What loads an adapter, a folder or a Hub id, with the model it was trained on."""
    folder = Path(adapter)
    if folder.is_dir() and not is_adapter(folder):
        return None
    found = run_adapter(folder, export_anyway=True) if folder.is_dir() else None
    load = _original_load(found[0] if found else None, folder)
    if load is None:
        return None
    kept = {k: load[k] for k in ("model", "tokenizer", "model_args", "chat_template")}
    if (folder / "tokenizer_config.json").is_file():
        kept["tokenizer"] = str(folder)
    return {**kept, "adapter": str(adapter)}


def adapter_takes_template(
    run_dir: str | Path, model_dir: str | Path, *, recipe: Any = None
) -> bool:
    """Whether an adapter was trained on its run's own chat template together with token rows."""
    run = Path(run_dir)
    if recipe is None and (run / "receipt.json").is_file():
        template = (_receipt(run).get("training") or {}).get("chat_template")
    else:
        recipe = recipe or _run_recipe(run)
        template = recipe and recipe.trainer_settings.chat_template
    if not template:
        return False
    config = _jdict(Path(model_dir) / "config.json")
    rows = {**config, **(config.get("text_config") or {})}.get("vocab_size")
    folders = (Path(model_dir), run / "export-adapter", run / "adapter")
    weights = next(
        (
            f / "adapter_model.safetensors"
            for f in folders
            if (f / "adapter_model.safetensors").is_file()
        ),
        None,
    )
    if weights is None or rows is None:
        return True
    return any(
        "trainable_tokens_delta" in n or rows in info.shape
        for n, info in read_safetensors_header(weights).tensors.items()
    )


def merged(
    run_dir: str | Path | None, adapter: str | Path, into: str | Path, *, recipe: Any = None
) -> Path:
    """Merge an adapter onto the model it was trained on, loaded the way its run loaded it."""
    from actuator import engine

    folder = Path(adapter)
    run = Path(run_dir) if run_dir is not None else None
    if folder.is_dir():
        found = run_adapter(folder, export_anyway=True)
        if found is not None:
            run = found[0]
    load = _original_load(run, folder, recipe)
    if load is None:
        raise ActuatorRefusal(f"{folder} names no base model; export with --adapter.")
    model = load["model"]
    customized = load["chat_template"] or load["model_args"] or load["tokenizer"]
    if not customized and load["kind"] != "reward":
        from actuator.adapters.mlx._peft import is_peft_adapter_dir, mlx_peft_ineligible_reason

        templated = run is not None and adapter_takes_template(run, folder, recipe=recipe)
        if (
            is_peft_adapter_dir(folder)
            and not templated
            and not mlx_peft_ineligible_reason(model, folder, read_hub=True, check_platform=True)
        ):
            from actuator.adapters.mlx import MLX_WEIGHTS, fuse_peft_adapter_mlx

            print(f"Merging adapter onto {model} (mlx) ...", flush=True)
            return fuse_peft_adapter_mlx(
                pinned_snapshot(model, MLX_WEIGHTS), folder, Path(into), spec=model
            )
    missing = engine.unavailable("trl")
    if missing is not None:
        raise missing
    from actuator.recipes.pipeline import run_measurement

    print(f"Merging adapter onto {model} ...", flush=True)
    merge = {
        "kind": load.pop("kind"),
        "vllm": load.pop("vllm"),
        "adapter": str(folder),
        "trained": _jdict(run / "trained.json").get("merge") if run else None,
        "export": str(into),
    }
    run_measurement({**load, "merge": merge}, "the trained adapter", doing="Merging")
    return Path(into)


def training_rows(run_dir: str | Path) -> Path | None:
    dataset = (_receipt(Path(run_dir)).get("run") or {}).get("dataset")
    file = Path(str(dataset)).expanduser() if dataset else None
    return file if file is not None and file.is_file() else None


def system_prompt(run_dir: str | Path) -> str | None:
    rows = training_rows(run_dir)
    text = _jdict(rows.parent / "split.json").get("system_prompt") if rows else None
    return text if isinstance(text, str) and text else None


def qat_scheme(run_dir: str | Path) -> str | None:
    scheme = (_receipt(Path(run_dir)).get("training") or {}).get("qat_scheme")
    return str(scheme) if scheme else None


def trained_as_chat(
    run_dir: Path | None, rows_file: str | Path | None, *, recipe: Any = None
) -> bool | None:
    """Whether a run would frame a file's rows as chat; None when nothing says how it trained."""
    recipe = recipe or (_run_recipe(run_dir) if run_dir and rows_file else None)
    if recipe is None or rows_file is None:
        return None
    from actuator.adapters.trl.appliance import trained_as_chat as rule

    on_rows = recipe.transform.model_copy(update={"dataset": str(rows_file)})
    return rule(recipe.model_copy(update={"transform": on_rows}))


def ollama_names(name: str, types: Sequence[str]) -> list[str]:
    """One name for each type: ``name`` alone, or with several types ``name:<type>``."""
    head, colon, tag = name.rpartition(":")
    prefix = f"{tag}-" if colon and "/" not in tag else ""
    base = head if prefix else name
    names = [name] if len(types) == 1 else [f"{base}:{prefix}{kind}" for kind in types]
    for made in names:
        if not _OLLAMA_NAME.fullmatch(made):
            raise ActuatorRefusal(
                f"--ollama {name}: Ollama would refuse {made}.",
                code="ollama_name_invalid",
                facts={"name": name},
            )
    return names


def ollama_listed() -> list[str] | None:
    """The models Ollama has; None when it isn't here or doesn't answer."""
    ollama = shutil.which("ollama")
    if ollama is None:
        return None
    try:
        done = subprocess.run(
            [ollama, "list"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    first = (line.split()[0] for line in done.stdout.splitlines() if line.strip())
    return [name for name in first if name != "NAME"]


def _ollama_key(name: str) -> tuple[str, ...]:
    """A name as Ollama compares it: host, owner, model and tag, with its defaults filled in."""
    bare = re.sub(r"^[A-Za-z]+://", "", name)
    path, colon, tag = bare.rpartition(":")
    if not colon or "/" in tag:
        path = bare
        tag = "latest"
    parts = path.lower().split("/")[-3:]
    return (*("registry.ollama.ai", "library")[: 3 - len(parts)], *parts, tag.lower())


def ollama_taken(names: Sequence[str]) -> list[str] | None:
    listed = ollama_listed()
    if listed is None:
        return None
    held = {_ollama_key(n) for n in listed}
    return [n for n in names if _ollama_key(n) in held]


def refuse_taken_ollama(names: Sequence[str], *, replace: bool) -> None:
    taken = None if replace else ollama_taken(names)
    if taken:
        raise ActuatorRefusal(
            f"Ollama already has {', '.join(taken)}; pass --replace or choose another name.",
            code="ollama_name_taken",
            facts={"names": taken},
        )


def refuse_without_ollama() -> None:
    if shutil.which("ollama") is None:
        raise ActuatorRefusal(
            "--ollama needs Ollama (https://ollama.com/download).", code="ollama_missing"
        )


def add_to_ollama(folder: Path, modelfiles: Mapping[str, Path], *, replace: bool) -> None:
    """``ollama create`` each name from its Modelfile; the files stay when Ollama takes none."""
    create = {name: ["ollama", "create", name, "-f", str(at)] for name, at in modelfiles.items()}

    def stopped(why: str, *wanted: str, **details: Any) -> ActuatorRefusal:
        then = "; ".join(" ".join(create[n]) for n in wanted)
        return ActuatorRefusal(
            f"The GGUF files and their Modelfiles are in {folder}, but {why}, run: {then}",
            **details,
        )

    if shutil.which("ollama") is None:
        why = "Ollama is not installed here. Once it is (https://ollama.com/download)"
        raise stopped(why, *create, code="ollama_missing")
    taken = [] if replace else ollama_taken(list(create))
    if taken is None:
        why = "Ollama did not answer `ollama list`, so nothing was added to it. Once it is running"
        raise stopped(why, *create)
    if taken:
        why = f"Ollama now has a model named {', '.join(taken)}, which was not replaced. To do so"
        raise stopped(why, *taken, code="ollama_name_taken", facts={"names": taken})
    for name, command in create.items():
        print(f"Adding it to Ollama as {name} ...", flush=True)
        ran = subprocess.run(command, capture_output=True, text=True, errors="replace", check=False)
        if ran.returncode != 0:
            print(ran.stdout + ran.stderr, end="", file=sys.stderr)
            why = (
                f"ollama create {name} exited {ran.returncode} (see above). Once Ollama is running"
            )
            raise stopped(why, name)
