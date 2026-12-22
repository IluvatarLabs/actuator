"""Local artifact inspection, data overlap, vision dataset, and compat context helpers."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat.traits import (
    _get_attr_or_key,
    _read_json_dict,
    _schema_bool,
    inspect_model_traits,
)
from actuator.recipes.contracts import (
    BARE_EXPORT_ARTIFACT_ORDER,
    CompatContext,
    CompatIssue,
)
from actuator.recipes.hardware import detect
from actuator.recipes.schema import OPENENV, ApplianceRecipe

_IMAGE_COLUMN_NAMES: frozenset[str] = frozenset({"image", "images"})
_DOCKER_INFO_TIMEOUT = 5.0
_SDFT_ONLY_KINDS = frozenset(("self-distill", "self_distill", "sdft", "opsd"))


def _is_quantized_local_artifact(raw_path: str | Path | None) -> bool:
    if raw_path is None:
        return False
    text = str(raw_path).strip()
    if not text:
        return False
    if text.lower().endswith(".gguf"):
        return True
    p = Path(text).expanduser()
    if p.is_file():
        return p.suffix.lower() == ".gguf"
    if not p.is_dir():
        return False
    if (p / "adapter_config.json").is_file() and not (p / "config.json").is_file():
        return False
    if (p / "quantize_config.json").is_file():
        return True
    cfg = _read_json_dict(p / "config.json")
    if cfg is not None:
        if cfg.get("quantization") is not None or cfg.get("quantization_config") is not None:
            return True
    elif any(child.suffix.lower() == ".gguf" for child in p.iterdir() if child.is_file()):
        return True
    try:
        return inspect_model_traits(p, allow_hub=False).is_quantized
    except (OSError, ValueError, ActuatorRefusal):
        return False


def _is_local_specialist_bundle_dir(raw_path: str | Path | None) -> bool:
    if raw_path is None:
        return False
    p = Path(str(raw_path)).expanduser()
    doc = _read_json_dict(p / "bundle_manifest.json") if p.is_dir() else None
    return bool(doc and doc.get("kind") in ("decision", "router", "cartridge", "reward_head"))


def _read_local_artifact_acl_scope(raw_path: str | Path | None) -> str | None:
    if raw_path is None:
        return None
    p = Path(str(raw_path)).expanduser()
    if not p.exists():
        return None
    cands = (
        (p / "bundle_manifest.json", p / "receipt.json", p.parent / "receipt.json")
        if p.is_dir()
        else (p.parent / "receipt.json",)
    )
    for cand in cands:
        doc = _read_json_dict(cand) if cand.is_file() else None
        if doc is None:
            continue
        raw_s = doc.get("acl_scope") or (
            doc["traded"].get("acl_scope") if isinstance(doc.get("traded"), Mapping) else None
        )
        if isinstance(raw_s, str) and raw_s.strip():
            return raw_s.strip()
    return None


def _resolve_mlx_config_dir_for_compat(step_model: str | None) -> Path | None:
    if not step_model:
        return None
    from actuator.recipes.schema import hub_source

    raw = str(step_model).strip()
    if not raw:
        return None
    local = Path(raw).expanduser()
    if local.is_dir() and (local / "config.json").is_file():
        return local
    if local.exists():
        return None
    repo_id, revision = hub_source(raw)
    try:
        from huggingface_hub import hf_hub_download

        cfg_file = hf_hub_download(
            repo_id=repo_id, filename="config.json", revision=revision, local_files_only=True
        )
        return Path(cfg_file).parent
    except (ImportError, OSError, ValueError):
        return None


def _select_bare_export_artifact(available: Collection[str]) -> str | None:
    avail_norm = {str(k).strip().lower().replace("-", "_") for k in available if str(k).strip()}
    return next((k for k in BARE_EXPORT_ARTIFACT_ORDER if k in avail_norm), None)


def _resolve_export_selected_outputs(
    producer_outputs: Collection[str],
    explicit_artifact: str,
) -> frozenset[str]:
    art_norm = str(explicit_artifact or "").strip().lower().replace("-", "_")
    if art_norm:
        return frozenset({art_norm})
    sel = _select_bare_export_artifact(producer_outputs)
    if sel is not None:
        return frozenset({sel})
    return frozenset(
        str(k).strip().lower().replace("-", "_") for k in producer_outputs if str(k).strip()
    )


def _canonical_data_ref(ref: str | None) -> str | None:
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    p = Path(text).expanduser()
    if p.exists() or text.startswith(("/", "./", "../", "~")):
        try:
            return str(p.resolve())
        except OSError:
            return str(p.absolute())
    return text


def _find_local_run_dir(source: str | None) -> Path | None:
    if not source:
        return None
    p = Path(source).expanduser()
    if not p.exists():
        return None
    try:
        resolved = p.absolute()
    except OSError:
        return None
    return next((f for f in (resolved, resolved.parent) if (f / "receipt.json").is_file()), None)


def _local_run_has_train_rows(source: str | None) -> bool:
    run_dir = _find_local_run_dir(source)
    doc = _read_json_dict(run_dir / "receipt.json") if run_dir is not None else None
    dataset = (
        doc.get("run", {}).get("dataset") if doc and isinstance(doc.get("run"), Mapping) else None
    )
    return bool(dataset and Path(str(dataset)).expanduser().is_file())


def _local_run_has_unseen_split(source: str | None) -> bool:
    run_dir = _find_local_run_dir(source)
    doc = _read_json_dict(run_dir / "receipt.json") if run_dir is not None else None
    dataset = (
        doc.get("run", {}).get("dataset") if doc and isinstance(doc.get("run"), Mapping) else None
    )
    if not dataset:
        return False
    try:
        from actuator.eval import heldout

        return heldout.unseen(str(dataset)) is not None
    except (ImportError, OSError, ValueError):
        return False


def _check_data_overlap(
    cal_raw: str | None,
    eval_raw: str | None,
    *,
    block: str,
    cal_label: str | None = None,
    eval_label: str | None = None,
) -> CompatIssue | None:
    cal_ref = _canonical_data_ref(cal_raw)
    eval_ref = _canonical_data_ref(eval_raw)
    if not cal_ref or not eval_ref:
        return None
    if cal_ref == eval_ref:
        msg = (
            (
                f"{cal_label} and {eval_label} both resolve to {cal_ref}; calibration data "
                "must be strictly disjoint from evaluation data."
            )
            if cal_label and eval_label
            else (
                f"Calibration data ({cal_ref}) and evaluation data ({eval_ref}) resolve to "
                "the exact same dataset; calibration must be strictly disjoint from verdict "
                "data."
            )
        )
        facts = (
            {"calibration_source": cal_label, "eval_source": eval_label, "path": cal_ref}
            if cal_label and eval_label
            else {"calibration_data": cal_ref, "eval_data": eval_ref}
        )
        return CompatIssue(
            state="incompatible",
            code="calibration_eval_overlap",
            block=block,
            message=msg,
            remedy="Provide a separate held-out file for eval_data / --eval-data.",
            facts=facts,
        )
    cal_path = Path(cal_ref)
    eval_path = Path(eval_ref)
    if cal_path.is_file() and eval_path.is_file():
        from actuator.actuators._calibration import assert_disjoint_files

        try:
            assert_disjoint_files(cal_path, eval_path)
        except ActuatorRefusal as exc:
            return CompatIssue(
                state="incompatible",
                code="calibration_eval_overlap",
                block=block,
                message=str(exc),
                remedy="Provide a separate held-out file for eval_data / --eval-data.",
                facts=dict(exc.facts),
            )
    return None


def _row_has_vision_content(row: Mapping[str, Any]) -> bool:
    if any(str(k).strip().lower() in _IMAGE_COLUMN_NAMES for k in row):
        return True
    for key in ("messages", "conversations"):
        turns = row.get(key)
        if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
            continue
        for turn in turns:
            content = turn.get("content") if isinstance(turn, Mapping) else None
            if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                continue
            if any(
                isinstance(part, Mapping)
                and str(part.get("type") or "").strip().lower() in ("image", "image_url")
                for part in content
            ):
                return True
    return False


def _first_local_dataset_row(dataset: Any) -> Mapping[str, Any] | None:
    if not isinstance(dataset, (str, Path)):
        return None
    raw = str(dataset).strip()
    if not raw or raw.startswith(("example:", "local:", "env:", "harbor:", "openenv:", "vf:")):
        return None
    path = Path(raw).expanduser()
    try:
        if not path.is_file():
            return None
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        obj = json.loads(stripped)
                        return obj if isinstance(obj, Mapping) else None
        elif suffix in (".csv", ".tsv"):
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t" if suffix == ".tsv" else ",")
                for row in reader:
                    return dict(row)
                if reader.fieldnames:
                    return {str(n): "" for n in reader.fieldnames if n is not None}
        elif suffix == ".json" and path.stat().st_size <= 2 * 1024 * 1024:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, Mapping):
                return obj
            if isinstance(obj, list) and obj and isinstance(obj[0], Mapping):
                return obj[0]
    except (OSError, ValueError, TypeError):
        return None
    return None


def _has_vision_dataset(
    transform: Mapping[str, Any] | None,
    *,
    opts: Mapping[str, Any] | None = None,
    dataset_columns: Sequence[str] | None = None,
) -> bool:
    o = opts or {}
    tr = transform or {}
    if _schema_bool(o.get("has_images")) or _schema_bool(o.get("vision")):
        return True
    raw_img = o.get("images")
    if (
        (isinstance(raw_img, bool) and raw_img)
        or (isinstance(raw_img, (int, float)) and not isinstance(raw_img, bool) and raw_img > 0)
        or (
            isinstance(raw_img, Sequence)
            and not isinstance(raw_img, (str, bytes))
            and len(raw_img) > 0
        )
    ):
        return True
    cols = dataset_columns if dataset_columns is not None else o.get("dataset_columns")
    if isinstance(cols, Sequence) and not isinstance(cols, (str, bytes)):
        if any(str(c).strip().lower() in _IMAGE_COLUMN_NAMES for c in cols):
            return True
    col_map = tr.get("columns") if isinstance(tr.get("columns"), Mapping) else o.get("columns")
    if isinstance(col_map, Mapping) and any(
        str(v).strip().lower() in _IMAGE_COLUMN_NAMES for v in col_map.values()
    ):
        return True
    row = _first_local_dataset_row(tr.get("dataset") or o.get("dataset"))
    return bool(row is not None and _row_has_vision_content(row))


def _docker_running() -> bool:
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return False
    try:
        probe = subprocess.run(
            [docker_bin, "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_DOCKER_INFO_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _cached_is_moe(model: str | None) -> bool | None:
    if not isinstance(model, str) or not model.strip():
        return None
    from actuator.recipes import memory

    try:
        shape = memory._extract_shape(memory._config_json(model, read_hub=False))
    except (
        memory._Offline,
        memory.Unavailable,
        ActuatorRefusal,
        OSError,
        ValueError,
        TypeError,
        KeyError,
    ):
        return None
    return None if shape is None else shape.num_experts > 0


def _is_openenv_docker(environment: str | None) -> bool:
    if not environment or not str(environment).strip().lower().startswith(OPENENV):
        return False
    return str(environment).strip()[len(OPENENV) :].strip().lower().startswith("docker://")


def _is_sdft_only(recipe: Any, transform: Any) -> bool:
    kind = str(_get_attr_or_key(transform, "kind", "") or "").strip().lower()
    goal = (
        str(_get_attr_or_key(transform, "goal", "") or _get_attr_or_key(recipe, "goal", "") or "")
        .strip()
        .lower()
    )
    return kind in _SDFT_ONLY_KINDS or goal in _SDFT_ONLY_KINDS


def compat_context_for(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
    hardware: Any = None,
) -> CompatContext:
    """Build the shared :class:`CompatContext` from ``recipe`` and local host metadata."""
    pre_flight = getattr(recipe, "pre_flight", None)
    allow_high_lr = bool(pre_flight is not None and getattr(pre_flight, "allow_high_lr", False))
    num_processes = int(processes if processes is not None else os.environ.get("WORLD_SIZE", "1"))
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    fsdp_enabled = bool(
        os.environ.get("ACCELERATE_USE_FSDP")
        or os.environ.get("FSDP_SHARDING_STRATEGY")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
    )
    transform = getattr(recipe, "transform", None)
    kind = str(getattr(transform, "kind", "") or "").strip().lower()
    env_spec = str(getattr(transform, "environment", None) or "")
    docker_available = _docker_running() if _is_openenv_docker(env_spec) else None

    dataset_columns: tuple[str, ...] | None = None
    dataset = getattr(transform, "dataset", None)
    if (
        _is_sdft_only(recipe, transform)
        and not bool(getattr(transform, "skald_enabled", False))
        and dataset is not None
    ):
        from actuator.recipes.pipeline import FlowError, _first_row, local_dataset_path

        try:
            local_path = local_dataset_path(dataset)
        except FlowError:
            local_path = None
        if local_path is not None and local_path.is_file():
            row = _first_row(local_path, transform.kind)
            if isinstance(row, Mapping):
                dataset_columns = tuple(str(k) for k in row.keys())

    resolved_hw = hardware if hardware is not None else (detect() if kind == "mopd" else None)
    return CompatContext(
        docker_available=docker_available,
        is_moe=_cached_is_moe(getattr(recipe, "model", None)),
        dataset_columns=dataset_columns,
        allow_high_lr=allow_high_lr,
        fsdp_enabled=fsdp_enabled,
        num_processes=num_processes,
        hardware=resolved_hw,
    )
