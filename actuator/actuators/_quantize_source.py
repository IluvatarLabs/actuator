"""Model-source resolution, run/adapter integrity checks, Ollama naming, and calibration helpers."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators._quantize_source_resolve import (
    GGUF_DROPS_OUTPUT as GGUF_DROPS_OUTPUT,
    INSTALLER as INSTALLER,
    _HUB_REPO_RE as _HUB_REPO_RE,
    _HUB_REVISION_RE as _HUB_REVISION_RE,
    _KEPT as _KEPT,
    _MTP_FAMILY as _MTP_FAMILY,
    _TRUE_ENV as _TRUE_ENV,
    _conversion_blocked as _conversion_blocked,
    _env_offline as _env_offline,
    _holds_model as _holds_model,
    _installer as _installer,
    _read_json_dict,
    _refuse_images as _refuse_images,
    _refuse_mlx_unloadable as _refuse_mlx_unloadable,
    _refuse_reward_model as _refuse_reward_model,
    _refuse_unconvertible as _refuse_unconvertible,
    _retained_artifact_record,
    _split_hub_spec as _split_hub_spec,
    _tools as _tools,
    _unwrap_local_model_dir as _unwrap_local_model_dir,
    _verify_digest,
    held_back_by,
    is_adapter,
    is_hub_repo_id as is_hub_repo_id,
    kept_model,
    refuse_dropped_output as refuse_dropped_output,
    refuse_held,
    resolve_model_source as resolve_model_source,
    run_export as run_export,
    run_export_with_state as run_export_with_state,
    tools_facts as tools_facts,
    tools_refusal as tools_refusal,
)
from actuator.actuators.export import ExportArtifact, export_backend_native
from actuator.errors import ActuatorRefusal

CALIBRATION_ROWS = 512
_OLLAMA_HOST = r"(?:[A-Za-z]+://)?[A-Za-z0-9_][A-Za-z0-9_.:\-]{0,349}"
_OLLAMA_NAMESPACE = r"[A-Za-z0-9_][A-Za-z0-9_\-]{0,79}"
_OLLAMA_PART = r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,79}"
_OLLAMA_NAME = re.compile(
    rf"(?:(?:{_OLLAMA_HOST}/)?{_OLLAMA_NAMESPACE}/)?{_OLLAMA_PART}(?::{_OLLAMA_PART})?"
)


def select_run_adapter(run_dir: str | Path) -> Path | None:
    run = Path(run_dir).expanduser().absolute()
    if not run.is_dir():
        return None
    candidates: list[Path] = []
    if (run / "receipt.json").is_file():
        exported = _read_json_dict(run / "receipt.json").get("export") or {}
        if isinstance(exported, Mapping):
            if exported.get("adapter_path"):
                candidates.append(run / Path(str(exported["adapter_path"])).name)
            retained = exported.get("retained_artifacts")
            if isinstance(retained, Mapping):
                for rec_key, rec in retained.items():
                    if isinstance(rec, Mapping) and str(rec.get("kind") or "") == "adapter":
                        candidates.append(
                            run / (Path(str(rec["path"])).name if rec.get("path") else str(rec_key))
                        )
            for blk in (
                exported,
                exported.get("kept") if isinstance(exported.get("kept"), Mapping) else {},
            ):
                if (isinstance(blk, Mapping)) and (blk.get("path")):
                    cand = run / Path(str(blk["path"])).name
                    if is_adapter(cand):
                        candidates.append(cand)
    candidates.extend((run / "export-adapter", run / "adapter"))
    seen: set[Path] = set()
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            if is_adapter(cand):
                return cand
    return None


def run_adapter(path: str | Path, *, export_anyway: bool = False) -> tuple[Path, Path, bool] | None:
    from actuator.audit.receipt import read_receipt

    candidate = Path(path).expanduser().absolute()
    run = candidate.parent
    if not is_adapter(candidate):
        return None
    has_receipt = (run / "receipt.json").is_file()
    exported = (read_receipt(run).get("export") or {}) if has_receipt else {}
    rec = _retained_artifact_record(run, candidate, exported) if has_receipt else None
    if rec is not None:
        held = bool(rec.get("held")) or bool(rec.get("blocked")) or bool(exported.get("blocked"))
        if held:
            refuse_held(run, candidate, export_anyway=export_anyway)
        recorded = rec.get("sha256") or rec.get("digest")
    else:
        found = kept_model(run) if has_receipt else None
        if found is None or found[0].name != candidate.name:
            blocked = held_back_by(candidate)
            if blocked is None:
                return None
            refuse_held(blocked, candidate, export_anyway=export_anyway)
            if has_receipt and candidate.name in ("export-adapter", "adapter"):
                raise ActuatorRefusal(
                    (
                        f"{candidate} is inside run {run}, but its receipt records no "
                        f"verified digest for {candidate.name}. Refusing to use an unverified "
                        "adapter with that run's metadata."
                    )
                )
            return blocked, candidate, True
        held = found[1]
        if held:
            refuse_held(run, candidate, export_anyway=export_anyway)
        recorded = (exported.get("kept") or {}).get("digest") if held else exported.get("digest")
    _verify_digest(candidate, run, recorded, kind="adapter")
    return run, candidate, held


def merges_here() -> bool:
    from actuator import engine

    return engine.unavailable("trl") is None or engine.unavailable("mlx") is None


def _is_commit_sha(value: str | None) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(c in "0123456789abcdefABCDEF" for c in value)
    )


def _pinned_adapter_model(
    run: Path | None, adapter: Path, load_model: str, *, recipe: Any = None
) -> str:
    from actuator.recipes.schema import hub_source

    source, rev = hub_source(str(load_model))
    if Path(source).expanduser().exists() or _is_commit_sha(rev):
        return str(load_model)
    candidates: list[str] = []

    def _collect(spec: Any, extra_rev: Any = None) -> None:
        if not isinstance(spec, str) or not spec.strip():
            return
        s_src, s_rev = hub_source(spec)
        s_rev = (
            extra_rev.strip()
            if (s_rev is None and isinstance(extra_rev, str) and extra_rev.strip())
            else s_rev
        )
        if s_src == source and s_rev:
            candidates.append(s_rev)

    cfg = _read_json_dict(adapter / "adapter_config.json")
    if cfg:
        _collect(cfg.get("base_model_name_or_path"), cfg.get("revision"))
    orig = getattr(recipe, "original_sources", None) if recipe is not None else None
    if isinstance(orig, Mapping) and isinstance(orig.get("model"), Mapping):
        _collect(orig["model"].get("effective"), orig["model"].get("revision"))
    if run is not None and (run / "receipt.json").is_file():
        receipt = _read_json_dict(run / "receipt.json")
        sources = (receipt.get("provenance") or {}).get("original_sources") or {}
        if isinstance(sources, dict) and isinstance(sources.get("model"), dict):
            _collect(sources["model"].get("effective"), sources["model"].get("revision"))
        training = receipt.get("training")
        if isinstance(training, dict):
            _collect(training.get("base_model"), training.get("base_model_revision"))
    for cand in candidates:
        if _is_commit_sha(cand):
            return f"{source}@{cand}"
    return (
        f"{source}@{rev}"
        if rev
        else (f"{source}@{candidates[0]}" if candidates else str(load_model))
    )


def _run_recipe(run: Path) -> Any | None:
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.schema import load_recipe

    written = run / "recipe.yaml"
    receipt = read_receipt(run) if (run / "receipt.json").is_file() else {}
    source = (receipt.get("run") or {}).get("source")
    recipe_file = written if written.is_file() else (Path(str(source)) if source else None)
    return load_recipe(recipe_file) if (recipe_file is not None and recipe_file.is_file()) else None


def _original_load(recipe: Any) -> dict[str, Any]:
    from actuator.adapters.trl.appliance import template_source

    return {
        "model": recipe.model,
        "tokenizer": recipe.tokenizer,
        "dtype": recipe.trainer_settings.dtype,
        "model_args": dict(recipe.model_args),
        "chat_template": template_source(recipe),
    }


def _merge_load(run: Path | None, adapter: Path, *, recipe: Any = None) -> dict[str, Any]:
    resolved = recipe if recipe is not None else (_run_recipe(run) if run is not None else None)
    if resolved is not None:
        from actuator.adapters.trl.appliance import synced_to_vllm

        orig_load = _original_load(resolved)
        orig_load["model"] = _pinned_adapter_model(
            run, adapter, str(orig_load["model"]), recipe=resolved
        )
        return {**orig_load, "kind": resolved.transform.kind, "vllm": synced_to_vllm(resolved)}
    from actuator.adapters.inference.transformers import adapter_base, named
    from actuator.audit.receipt import read_receipt

    base = adapter_base(str(adapter))
    if base is None:
        raise ActuatorRefusal(
            (
                f"{adapter} is a LoRA adapter that names no model it goes onto "
                "(base_model_name_or_path in its adapter_config.json), so it cannot be "
                "merged onto one. Export the adapter itself with --adapter. Nothing was "
                "exported."
            )
        )
    receipt = read_receipt(run) if run is not None and (run / "receipt.json").is_file() else {}
    training = receipt.get("training") or {}
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    effective = {
        role: rec.get("effective") for role, rec in sources.items() if isinstance(rec, dict)
    }
    kind = (receipt.get("run") or {}).get("transform")
    if kind is None:
        kind = (
            "reward"
            if str(_read_json_dict(adapter / "adapter_config.json").get("task_type") or "").upper()
            == "SEQ_CLS"
            else None
        )
    return {
        "model": _pinned_adapter_model(run, adapter, named(base)),
        "tokenizer": effective.get("tokenizer"),
        "dtype": (training.get("precision") or {}).get("dtype") or training.get("dtype"),
        "model_args": dict(training.get("model_args") or {}),
        "chat_template": effective.get("chat_template"),
        "kind": kind,
        "vllm": False,
    }


def _can_merge_with_mlx(
    run: Path | None, adapter: Path, load: Mapping[str, Any], *, recipe: Any = None
) -> bool:
    if (
        load.get("kind") == "reward"
        or load.get("chat_template")
        or load.get("model_args")
        or load.get("tokenizer")
    ):
        return False
    from actuator.adapters.mlx._peft import is_peft_adapter_dir, mlx_peft_ineligible_reason

    if not is_peft_adapter_dir(adapter) or (
        run is not None and adapter_takes_template(run, adapter, recipe=recipe)
    ):
        return False
    return (
        mlx_peft_ineligible_reason(str(load["model"]), adapter, read_hub=True, check_platform=True)
        is None
    )


def merged(
    run_dir: str | Path | None, adapter: str | Path, into: str | Path, *, recipe: Any = None
) -> Path:
    from actuator import engine

    run = Path(run_dir) if run_dir is not None else None
    adapter_path = Path(adapter)
    if adapter_path.is_dir():
        verified = run_adapter(adapter_path, export_anyway=True)
        if verified is not None:
            run = verified[0]
    load = _merge_load(run, adapter_path, recipe=recipe)
    if _can_merge_with_mlx(run, adapter_path, load, recipe=recipe):
        from actuator.adapters.mlx import MLX_WEIGHTS, fuse_peft_adapter_mlx
        from actuator.adapters.trl.methods import pinned_snapshot

        base_dir = pinned_snapshot(str(load["model"]), MLX_WEIGHTS)
        print(f"Merging the trained adapter onto {load['model']} (mlx) ...", flush=True)
        return fuse_peft_adapter_mlx(base_dir, adapter_path, Path(into), spec=str(load["model"]))
    missing = engine.unavailable("trl")
    if missing is not None:
        raise missing
    from actuator.recipes.pipeline import TRAINED_FILE, run_measurement

    trained = (
        _read_json_dict(run / TRAINED_FILE).get("merge")
        if (run is not None and (run / TRAINED_FILE).is_file())
        else None
    )
    print(f"Merging the trained adapter onto {load['model']} ...", flush=True)
    run_measurement(
        {
            **{k: load[k] for k in ("model", "tokenizer", "dtype", "model_args")},
            "chat_template": load["chat_template"],
            "merge": {
                "kind": load["kind"],
                "vllm": load["vllm"],
                "adapter": str(adapter_path),
                "trained": trained,
                "export": str(Path(into)),
            },
        },
        "the trained adapter",
        doing="Merging",
    )
    return Path(into)


def adapter_load(adapter: str | Path) -> dict[str, Any] | None:
    from actuator.adapters.inference.transformers import adapter_base, named
    from actuator.recipes.schema import hub_source

    folder = Path(adapter)
    if folder.is_dir() and not is_adapter(folder):
        return None
    base = adapter_base(str(adapter))
    if base is None:
        return None
    found = run_adapter(folder, export_anyway=True) if folder.is_dir() else None
    run_found = found[0] if found is not None else None
    recipe = _run_recipe(run_found) if run_found is not None else None
    pinned_base = named(base)
    if recipe is None:
        load: dict[str, Any] = {
            "model": _pinned_adapter_model(run_found, folder, pinned_base)
            if folder.is_dir()
            else pinned_base,
            "tokenizer": None,
        }
    else:
        load = _original_load(recipe)
        orig_model = str(load["model"])
        orig_src, orig_rev = hub_source(orig_model)
        if (
            not Path(orig_src).expanduser().exists()
            and orig_src == base[0]
            and base[1]
            and (_is_commit_sha(base[1]) or not _is_commit_sha(orig_rev))
        ):
            orig_model = pinned_base
        load["model"] = _pinned_adapter_model(run_found, folder, orig_model, recipe=recipe)
    load.pop("dtype", None)
    if (folder / "tokenizer_config.json").is_file():
        load["tokenizer"] = str(folder)
    return {**load, "adapter": str(adapter)}


def training_rows(run_dir: str | Path) -> Path | None:
    if not (Path(run_dir) / "receipt.json").is_file():
        return None
    from actuator.audit.receipt import read_receipt

    dataset = (read_receipt(run_dir).get("run") or {}).get("dataset")
    path = Path(str(dataset)).expanduser() if dataset else None
    return path if path is not None and path.is_file() else None


def system_prompt(run_dir: str | Path) -> str | None:
    rows = training_rows(run_dir)
    if rows is None:
        return None
    text = _read_json_dict(rows.parent / "split.json").get("system_prompt")
    return text if isinstance(text, str) and text else None


def qat_scheme(run_dir: str | Path) -> str | None:
    if not (Path(run_dir) / "receipt.json").is_file():
        return None
    from actuator.audit.receipt import read_receipt

    scheme = (read_receipt(run_dir).get("training") or {}).get("qat_scheme")
    return str(scheme) if scheme else None


def trained_as_chat(run_dir: str | Path, rows_file: str | Path, *, recipe: Any = None) -> bool:
    resolved = recipe if recipe is not None else _run_recipe(Path(run_dir))
    if resolved is None:
        return False
    from actuator.adapters.trl.appliance import trained_as_chat as engine_rule

    on_rows = resolved.transform.model_copy(update={"dataset": str(rows_file)})
    return engine_rule(resolved.model_copy(update={"transform": on_rows}))


def calibration_texts(
    model_dir: str | Path,
    rows_file: str | Path,
    limit: int = CALIBRATION_ROWS,
    *,
    chat: bool = False,
) -> list[str]:
    from actuator.adapters.inference.transformers import adapter_base, model_config
    from actuator.adapters.loading import loaders
    from actuator.data.rows import conversational, validate

    rows = validate(rows_file)
    config, _ = model_config(str(model_dir))
    _, tokenizer_class = loaders(None, config)
    if (Path(model_dir) / "tokenizer_config.json").is_file():
        tokenizer = tokenizer_class.from_pretrained(model_dir)
    else:
        base_info = adapter_base(str(model_dir))
        if base_info is not None:
            tokenizer = tokenizer_class.from_pretrained(base_info[0], revision=base_info[1])
        else:
            tokenizer = tokenizer_class.from_pretrained(model_dir)
    answer = {
        "prompt-completion": "completion",
        "unpaired-preference": "completion",
        "preference": "chosen",
    }
    eos = tokenizer.eos_token or ""
    texts: list[str] = []
    for row in rows.rows[:limit]:
        if rows.shape == "text":
            t = str(row["text"])
            texts.append(t if t.endswith(eos) else t + eos)
            continue
        if chat:
            row = conversational(row, rows.shape)
        if rows.shape == "messages":
            turns = list(row["messages"])
        else:
            prompt = row.get("prompt")
            reply = row.get(answer.get(rows.shape, ""))
            if isinstance(prompt, str):
                tail = (
                    (reply if reply.endswith(eos) else reply + eos)
                    if isinstance(reply, str)
                    else ""
                )
                texts.append(prompt + tail)
                continue
            turns = [*(prompt or []), *(reply or [])]
        texts.append(
            tokenizer.apply_chat_template(turns, tokenize=False)
            if tokenizer.chat_template
            else "\n".join(str(turn.get("content", "")) for turn in turns)
        )
    return texts


def ollama_names(name: str, types: Sequence[str]) -> list[str]:
    if len(types) == 1:
        names = [name]
    else:
        head, colon, tag = name.rpartition(":")
        base, tag = (head, f"{tag}-") if colon and "/" not in tag else (name, "")
        names = [f"{base}:{tag}{kind}" for kind in types]
    for each in names:
        if not _OLLAMA_NAME.fullmatch(each):
            raise ActuatorRefusal(
                (
                    f"--ollama {name}: Ollama would refuse the name {each}. Choose another "
                    "name. Nothing was exported."
                ),
                code="ollama_name_invalid",
                facts={"name": name},
            )
    return names


def ollama_listed() -> list[str] | None:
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
    return [
        row[0] for line in done.stdout.splitlines() if (row := line.split()) and row[0] != "NAME"
    ]


def _ollama_key(name: str) -> tuple[str, str, str, str]:
    rest = re.sub(r"^[A-Za-z]+://", "", name)
    head, colon, tag = rest.rpartition(":")
    rest, tag = (head, tag) if (colon and "/" not in tag) else (rest, "latest")
    parts = rest.split("/")
    host, namespace = (
        (parts[-3], parts[-2])
        if len(parts) >= 3
        else (
            ("registry.ollama.ai", parts[0])
            if len(parts) == 2
            else ("registry.ollama.ai", "library")
        )
    )
    return host.lower(), namespace.lower(), parts[-1].lower(), tag.lower()


def ollama_taken(names: Sequence[str]) -> list[str] | None:
    listed = ollama_listed()
    if listed is None:
        return None
    have = {_ollama_key(each) for each in listed}
    return [name for name in names if _ollama_key(name) in have]


def refuse_taken_ollama(names: Sequence[str], *, replace: bool) -> None:
    taken = None if replace else ollama_taken(names)
    if taken:
        one = len(taken) == 1
        raise ActuatorRefusal(
            (
                f"Ollama already has a model named {', '.join(taken)}, which adding this "
                f"model under {'that name' if one else 'those names'} would replace. Choose "
                f"another --ollama name, or add --replace to replace {'it' if one else 'them'}"
                ". Nothing was exported."
            ),
            code="ollama_name_taken",
            facts={"names": taken},
        )


def refuse_without_ollama() -> None:
    if shutil.which("ollama") is None:
        raise ActuatorRefusal(
            (
                "--ollama adds the model to Ollama, which is not installed on this computer. "
                "Install it from https://ollama.com/download and export again, or export the "
                "file alone, without --ollama. Nothing was exported."
            ),
            code="ollama_missing",
        )


def adapter(
    run_dir: str | Path | None,
    out: str | Path,
    source: str | Path | None = None,
    *,
    export_anyway: bool = False,
) -> ExportArtifact:
    if source is None and run_dir is None:
        raise ValueError("adapter() needs the run's folder or the adapter's")
    chosen = (
        Path(source).expanduser().absolute()
        if source is not None
        else (
            select_run_adapter(run_dir) or (Path(str(run_dir)).expanduser().absolute() / "adapter")
        )
    )
    if not (chosen / "adapter_config.json").is_file():
        raise ActuatorRefusal(
            (
                f"The run in {run_dir} kept no LoRA adapter (looked in {chosen}): a full "
                "fine-tune or merged-only run keeps no separate adapter. Export the trained "
                "model instead: --gguf, --torchao, --vllm or --mlx. Nothing was exported."
            )
        )
    owner_run = (
        Path(str(run_dir)).expanduser().absolute()
        if (run_dir is not None and (Path(str(run_dir)) / "receipt.json").is_file())
        else (chosen.parent if (chosen.parent / "receipt.json").is_file() else None)
    )
    if owner_run is not None:
        if run_adapter(chosen, export_anyway=export_anyway) is None:
            raise ActuatorRefusal(
                (
                    f"{chosen} is inside run {owner_run}, but its receipt records no verified "
                    f"digest for {chosen.name}. Refusing to export an unverified adapter. "
                    "Nothing was exported."
                )
            )
    else:
        blocked = held_back_by(chosen)
        if blocked is not None:
            refuse_held(blocked, chosen, export_anyway=export_anyway)
    return export_backend_native(chosen, out, exporter=shutil.copytree)


def adapter_takes_template(
    run_dir: str | Path, model_dir: str | Path, *, recipe: Any = None
) -> bool:
    run = Path(run_dir)
    if recipe is not None or not (run / "receipt.json").is_file():
        rec = recipe if recipe is not None else _run_recipe(run)
        if rec is None:
            return False
        from actuator.adapters.trl.appliance import template_source

        ts = getattr(rec, "trainer_settings", None)
        has_chat_template = bool(
            (getattr(ts, "chat_template", None) if ts is not None else None) or template_source(rec)
        )
    else:
        from actuator.audit.receipt import read_receipt

        has_chat_template = bool((read_receipt(run).get("training") or {}).get("chat_template"))
    if not has_chat_template:
        return False
    cfg = _read_json_dict(Path(model_dir) / "config.json")
    rows = {**cfg, **(cfg.get("text_config") or {})}.get("vocab_size") if cfg else None
    weights = next(
        (
            p
            for p in (
                Path(model_dir) / "adapter_model.safetensors",
                run / "export-adapter" / "adapter_model.safetensors",
                run / "adapter" / "adapter_model.safetensors",
            )
            if p.is_file()
        ),
        None,
    )
    if weights is None:
        return True
    with weights.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return rows is None or any(
        "trainable_tokens_delta" in name or rows in tensor["shape"]
        for name, tensor in header.items()
    )
