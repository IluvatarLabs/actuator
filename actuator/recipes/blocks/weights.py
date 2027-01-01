"""Writing trained weights to disk and handing them over: full weights, adapters and GGUF files."""

from __future__ import annotations

import contextlib
import inspect
import shutil
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators.export import ExportArtifact, export_lora_gguf, inspect_artifact
from actuator.audit.shipgate import GateVerdict
from actuator.compress.lora_gguf import _HF_MODEL_TYPE_TO_GGUF_ARCH
from actuator.doors.mergekit import merge_onto
from actuator.recipes.pipeline import types as flow
from actuator.recipes.schema import ApplianceRecipe
from actuator.recipes.traits import ENCODER_CONFIG_KEYS, PROCESSOR_FILES, inspect_model_traits

_BLEND = ".blend"
_MERGED = "export-native"


def _copy_missing_processor_files(model: Any, path: Path) -> None:
    """Copy base processor configs into a saved multimodal checkpoint (never adapters)."""
    if not (path / "config.json").is_file():
        return
    cfg = getattr(model, "config", None)
    if cfg is None or not any(getattr(cfg, key, None) for key in ENCODER_CONFIG_KEYS):
        return
    ref = getattr(cfg, "_name_or_path", None) or getattr(model, "name_or_path", None)
    if not isinstance(ref, str) or not ref.strip():
        return
    src = Path(ref).expanduser()
    if not src.is_dir():
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.methods import pinned_snapshot

            src = pinned_snapshot(ref, ())
    if not src.is_dir():
        return
    for name in PROCESSOR_FILES:
        file = src / name
        target = path / name
        if file.is_file() and not target.exists():
            shutil.copy2(file, target)


def _shares_storage(model: Any) -> bool:
    if getattr(model, "_actuator_shared_vllm", None) is not None:
        return True
    with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
        return any(
            p.untyped_storage().nbytes() != p.numel() * p.element_size() for p in model.parameters()
        )
    return False


def materialize_shared_state_dict(model: Any) -> dict[str, Any]:
    """A ``state_dict`` safetensors can write: every weight that shares storage is copied out."""
    import torch

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    embedding = model.get_input_embeddings().weight if tied else None
    state: dict[str, Any] = {}
    written: set[int] = set()
    for name, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor):
            state[name] = value
            continue
        if embedding is not None and name == "lm_head.weight":
            if value.data_ptr() == embedding.data_ptr() and value.shape == embedding.shape:
                continue
        storage = value.untyped_storage()
        whole = storage.nbytes() == value.numel() * value.element_size() and value.is_contiguous()
        if whole and storage.data_ptr() not in written:
            state[name] = value.detach()
            written.update({storage.data_ptr()} - {0})
        else:
            state[name] = value.detach().to("cpu", copy=True)
    return state


def save_model_and_tokenizer(source: tuple[Any, Any], path: Path) -> None:
    model, tokenizer = source
    accepted = inspect.signature(model.save_pretrained).parameters
    chosen: dict[str, Any] = {}
    if "save_embedding_layers" in accepted:
        chosen["save_embedding_layers"] = False
    elif "state_dict" in accepted and _shares_storage(model):
        chosen["state_dict"] = materialize_shared_state_dict(model)
    model.save_pretrained(path, max_shard_size="5GB", **chosen)
    tokenizer.save_pretrained(path)
    _copy_missing_processor_files(model, path)


def discard_scored(run_dir: Path) -> None:
    for name in (flow.SCORED_EXPORT, flow.SCORED_EXPORT + _BLEND):
        shutil.rmtree(run_dir / name, ignore_errors=True)


def trained_base(job: flow.Job) -> str:
    name = job.training.get("base_model") or job.recipe.model
    return flow.with_revision(name, job.training.get("base_model_revision")) or job.recipe.model


def merged_back(job: flow.Job, staged: Any) -> Any:
    """The staged weights blended back toward the original model, when ``merge_back`` asks."""
    from actuator.adapters.trl import methods

    blend = job.recipe.transform.merge_back
    if blend is None or job.training.get("merge_back_applied") or job.training.get("merge_back"):
        return staged
    base = trained_base(job)
    made_by = f"mergekit {blend.method} onto {base} (weight {blend.weight})"
    trained = Path(staged.path)
    mixed = trained.with_name(trained.name + _BLEND)
    with job.stage("save", "merge back") as said:
        merge_onto(
            methods.pinned_snapshot(base, methods.HF_WEIGHTS),
            trained,
            mixed,
            method=blend.method,
            weight=blend.weight,
            trained_tokenizer=job.recipe.trainer_settings.chat_template is not None,
        )
        shutil.rmtree(trained)
        mixed.replace(trained)
        shutil.rmtree(job.dir / flow.ADAPTER_DIR, ignore_errors=True)
        said |= {"status": "merged", "detail": made_by}
    return replace(inspect_artifact(trained), exporter=made_by)


def deliver(job: flow.Job, gate: GateVerdict) -> tuple[GateVerdict, dict[str, Any]]:
    """Hand the weights over, or leave them aside when the gate blocks."""
    scored = job.scored
    if scored is not None and job.recipe.eval.strict_gate and not gate.blocks_export:
        reason = f"EXPORT BLOCKED (--strict-gate): {scored.path} was scored, not GGUF LoRA bytes."
        gate = replace(gate, status="blocked", certified=False, blocks_export=True, reason=reason)
    if not job.is_adapter or (scored is not None and gate.blocks_export):
        judged, export = _deliver_merged(job, gate, scored or job.weights)
    elif scored is None:
        judged, export = _deliver_adapter(job, gate)
    else:
        judged = replace(scored, path=str(Path(scored.path).replace(job.dir / _MERGED)))
        _, export = _deliver_adapter(job, gate)
        export |= {"merged_path": judged.path, "merged_digest": judged.digest}
    if job.judged is not None:
        export |= {"scored_artifact": judged.path, "scored_artifact_sha256": judged.digest}
        if gate.certified and "lora_gguf_path" in export:
            reason = f"{gate.reason} The check scored {judged.path}, not the GGUF LoRA itself."
            gate = replace(gate, status="indeterminate", certified=False, reason=reason)
    return gate, export


def kept_record(path: Path, kind: str, digest: str | None, held: bool = False) -> dict[str, Any]:
    ids = {"sha256": digest, "digest": digest}
    return {"path": str(path), "kind": kind, **ids, "held": held, "blocked": held}


def _blocked_export(record: Mapping[str, Any], kept: ExportArtifact, note: str) -> dict[str, Any]:
    return {**record, "performed": False, "formats": [], "note": note, "kept": kept.as_dict()}


def _deliver_merged(
    job: flow.Job, gate: GateVerdict, staged: ExportArtifact
) -> tuple[ExportArtifact, dict[str, Any]]:
    held = gate.blocks_export
    target = Path(staged.path) if held else Path(staged.path).replace(job.dir / _MERGED)
    report = replace(staged, path=str(target))
    kept = {target.name: kept_record(target, "merged", report.digest, held)}
    record: dict[str, Any] = {
        "certified": gate.certified,
        "blocked": held,
        "retained_artifacts": kept,
    }
    adapter = job.dir / flow.ADAPTER_DIR
    if (adapter / "adapter_config.json").is_file():
        digest = inspect_artifact(adapter, format_name="adapter").digest
        kept[flow.ADAPTER_DIR] = kept_record(adapter, "adapter", digest, held)
        record |= {"adapter_path": str(adapter), "adapter_digest": digest}
    if held:
        note = "EXPORT BLOCKED (--strict-gate): a declared check regressed or failed."
        return report, _blocked_export(record, report, note)
    note = f"wrote {len(report.files)} file(s) at {report.path}; identity {report.digest}."
    done = {
        **record,
        **report.as_dict(),
        "performed": True,
        "formats": [report.format],
        "note": note,
    }
    return report, export_gguf_too(job, done)


def _deliver_adapter(job: flow.Job, gate: GateVerdict) -> tuple[ExportArtifact, dict[str, Any]]:
    found = job.weights
    record = {"certified": gate.certified, "blocked": gate.blocks_export}
    if gate.blocks_export:
        note = f"EXPORT BLOCKED (--strict-gate): the adapter is kept in {Path(found.path).name}/."
        return found, _blocked_export(record, found, note)
    target = job.dir / flow.EXPORT_ADAPTER_DIR
    flow.remove_path(target)
    if (job.dir / flow.TRAINED_FILE).is_file():
        shutil.copytree(found.path, target)
    else:
        Path(found.path).replace(target)
    report = replace(found, path=str(target))
    if job.recipe.saved_as != "lora-gguf":
        note = f"saved LoRA adapter at {report.path}; identity {report.digest}."
        done = {
            **record,
            **report.as_dict(),
            "performed": True,
            "formats": ["adapter"],
            "note": note,
        }
        return report, export_gguf_too(job, done)
    dtype = lora_gguf_dtype(job.recipe)
    file = job.dir / "export-lora-gguf" / f"adapter-{dtype}.gguf"
    file.parent.mkdir(parents=True, exist_ok=True)
    gguf = export_peft_adapter_to_lora_gguf(
        target,
        file,
        lora_dtype=dtype,
        model_hint=job.recipe.model,
        revision_hint=(job.recipe.model_args or {}).get("revision"),
        training=job.training,
    )
    return report, {
        **gguf.as_dict(),
        "performed": True,
        "formats": ["lora-gguf", "adapter"],
        "certified": False,
        "blocked": False,
        "adapter_path": str(target),
        "adapter_digest": report.digest,
        "lora_gguf_path": gguf.path,
        "lora_gguf_sha256": gguf.digest,
        "lora_dtype": dtype,
        "retained_artifacts": {
            target.name: kept_record(target, "adapter", report.digest),
            f"{file.parent.name}/{file.name}": kept_record(file, "lora-gguf", gguf.digest),
        },
        "scored_artifact_matches_delivery": False,
        "note": f"saved GGUF LoRA adapter ({dtype}) at {gguf.path}; identity {gguf.digest}.",
    }


def lora_gguf_dtype(recipe: ApplianceRecipe) -> str:
    return recipe.export.lora_dtype if recipe.export is not None else "q8_0"


def export_peft_adapter_to_lora_gguf(
    adapter_dir: Path,
    out_path: Path,
    *,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
    model_hint: str | None = None,
    revision_hint: str | None = None,
    training: Mapping[str, Any] | None = None,
) -> Any:
    config = flow.read_json(adapter_dir / "adapter_config.json")
    packed = (adapter_dir / "actuator_gguf_base.json").is_file()
    named = packed or config is None or base_gguf is not None or config.get("architecture")
    base = None
    if not named:
        hint = flow.with_revision(model_hint, revision_hint)
        base = flow.pinned_base_ref(adapter_dir, hint, {"training": training or {}})
    model_type = inspect_model_traits(base, allow_hub=False).model_type if base else None
    family = model_type.strip().lower() if model_type else ""
    arch = _HF_MODEL_TYPE_TO_GGUF_ARCH.get(family, family) if family else None
    return export_lora_gguf(
        adapter_dir, out_path, base_gguf=base_gguf, lora_dtype=lora_dtype, architecture=arch
    )


def export_gguf_too(job: flow.Job, export: dict[str, Any]) -> dict[str, Any]:
    from actuator.actuators import quantize

    recipe = job.recipe
    asked = recipe.export
    if asked is None or "gguf" not in recipe.formats:
        return export
    options = set(type(asked).model_fields) - {"lora_dtype"}
    settings = {**asked.model_dump(include=options), "quant": getattr(asked, "quant", None)}
    split = job.dir / "data" / "train.jsonl"
    named = Path(recipe.transform.dataset or split).expanduser()
    rows = next((p for p in (split, named) if p.is_file()), None)
    if rows is None:
        settings["imatrix"] = None
    out = job.dir / "export-gguf"
    ctx = quantize.ExportContext(Path(str(export["path"])), job.dir, recipe=recipe, rows=rows)
    written = quantize.run({**settings, "format": "gguf"}, out, ctx=ctx).files
    made = {
        "path": str(out),
        "files": [str(m.path) for _, m, _ in written],
        "types": [k for k, _, _ in written],
    }
    return {**export, "formats": [*export["formats"], "gguf"], "gguf": made}
