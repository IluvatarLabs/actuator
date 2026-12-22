"""Model weight materialization, native/adapter/GGUF/MLX export, and merge-back helpers."""

from __future__ import annotations

import inspect
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import HeldoutScore
from actuator.recipes.pipeline.types import (
    _ADAPTER_FILES,
    _BLEND,
    ADAPTER_DIR,
    EXPORT_ADAPTER_DIR,
    SCORED_EXPORT,
    PipelineResult,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source


def _has_shared_storage_views(model: Any) -> bool:
    if getattr(model, "_actuator_shared_vllm", None) is not None:
        return True
    params_fn = getattr(model, "parameters", None)
    if not callable(params_fn):
        return False
    try:
        for param in params_fn():
            untyped = getattr(param, "untyped_storage", None)
            if not callable(untyped):
                continue
            if (
                int(untyped().nbytes()) != int(param.numel()) * int(param.element_size())
                or int(param.storage_offset()) != 0
            ):
                return True
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return False


def materialize_shared_state_dict(model: Any) -> dict[str, Any]:
    """Build a safetensors-safe ``state_dict`` for models aliasing fused vLLM storage."""
    import torch

    raw_state: dict[str, Any] = model.state_dict()
    tied = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
    embed_tensor: Any = None
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            embed_tensor = getattr(get_emb(), "weight", None)
        except (AttributeError, RuntimeError, TypeError):
            embed_tensor = None
    if not isinstance(embed_tensor, torch.Tensor):
        for k in ("model.embed_tokens.weight", "transformer.wte.weight", "embed_tokens.weight"):
            if isinstance(raw_state.get(k), torch.Tensor):
                embed_tensor = raw_state[k]
                break
    embed_sig = (
        (int(embed_tensor.data_ptr()), int(embed_tensor.numel()), embed_tensor.dtype)
        if isinstance(embed_tensor, torch.Tensor)
        else None
    )
    out: dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for key, val in raw_state.items():
        if not isinstance(val, torch.Tensor):
            out[key] = val
            continue
        if (
            tied
            and key == "lm_head.weight"
            and embed_sig is not None
            and (int(val.data_ptr()), int(val.numel()), val.dtype) == embed_sig
        ):
            continue
        storage = val.untyped_storage()
        sptr = int(storage.data_ptr())
        needs_copy = (
            int(storage.nbytes()) != int(val.numel()) * int(val.element_size())
            or int(val.storage_offset()) != 0
            or not val.is_contiguous()
            or (sptr != 0 and sptr in seen_ptrs)
        )
        if needs_copy:
            out[key] = val.detach().to("cpu", copy=True)
        else:
            out[key] = val.detach()
            if sptr != 0:
                seen_ptrs.add(sptr)
    return out


def save_model_and_tokenizer(source: tuple[Any, Any], path: Path) -> None:
    model, tokenizer = source
    save_params = inspect.signature(model.save_pretrained).parameters
    adapter = "save_embedding_layers" in save_params
    chosen: dict[str, Any] = {"save_embedding_layers": False} if adapter else {}
    if not adapter and _has_shared_storage_views(model) and "state_dict" in save_params:
        chosen["state_dict"] = materialize_shared_state_dict(model)
    model.save_pretrained(path, max_shard_size="5GB", **chosen)
    tokenizer.save_pretrained(path)


def _keep_adapter(saved: Path, target: Path, tokenizer: Any) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for name in _ADAPTER_FILES:
        shutil.copy2(saved / name, target / name)
    tokenizer.save_pretrained(target)


def _maybe_export_recipe_gguf(
    recipe: ApplianceRecipe, gate: Any, run_dir: Path, export: dict[str, Any]
) -> dict[str, Any]:
    export_cfg = getattr(recipe, "export", None)
    if export_cfg is None or str(getattr(export_cfg, "format", "")).strip().lower() != "gguf":
        return export
    if (
        getattr(gate, "blocks_export", False)
        or not export.get("performed")
        or not export.get("path")
        or export.get("gguf")
    ):
        return export
    from actuator.actuators import quantize

    model_path = Path(str(export["path"]))
    gguf_out = run_dir / "export-gguf"
    qspec = getattr(export_cfg, "quant", None)
    types = (
        [t.strip().lower() for t in str(qspec).split(",") if t.strip()]
        if qspec
        else [quantize.GGUF_DEFAULT]
    )
    cal_mode = export_cfg.calibration_mode or "full"
    cal_norm = str(cal_mode).strip().lower()
    wants_cal = export_cfg.imatrix is True or (
        export_cfg.imatrix is not False
        and (
            cal_norm in ("assistant-only", "assistant-dense", "assistant-masked")
            or any(
                x is not None
                for x in (
                    export_cfg.target_vram,
                    export_cfg.max_kld,
                    export_cfg.allocation,
                    export_cfg.prune_experts,
                    export_cfg.trim_vocab,
                )
            )
        )
    )
    calibration, calibration_data = (
        _gguf_calibration_inputs(recipe, run_dir, model_path, cal_norm)
        if wants_cal
        else (None, None)
    )
    merged_staging: Path | None = None
    whole = model_path
    try:
        if quantize.is_adapter(model_path):
            merged_staging = run_dir / ".export-gguf.merged"
            if merged_staging.exists():
                shutil.rmtree(merged_staging)
            whole = quantize.merged(run_dir, model_path, merged_staging, recipe=recipe)
        written = quantize.gguf(
            whole,
            gguf_out,
            types,
            calibration=calibration,
            calibration_data=calibration_data,
            system=recipe.transform.system_prompt,
            judge_run=run_dir
            if (
                (run_dir / "receipt.json").is_file() or (run_dir / "data" / "train.jsonl").is_file()
            )
            else None,
            target_vram=export_cfg.target_vram,
            max_kld=export_cfg.max_kld,
            alloc_mode=export_cfg.alloc_mode or "imatrix",
            allocation=export_cfg.allocation,
            calibration_mode=cal_mode,
            calibration_mix=0.3
            if export_cfg.calibration_mix is None
            else float(export_cfg.calibration_mix),
            context=None if export_cfg.context is None else int(export_cfg.context),
            kv_quant=export_cfg.kv_quant or "f16",
            prune_experts=export_cfg.prune_experts,
            trim_vocab=export_cfg.trim_vocab,
            allow_custom_runtime=bool(export_cfg.allow_custom_runtime),
        )
    finally:
        if merged_staging is not None:
            shutil.rmtree(merged_staging, ignore_errors=True)
    updated = {
        **export,
        "gguf": {
            "path": str(gguf_out),
            "files": [str(a.path) for _, a, _ in written],
            "types": [k for k, _, _ in written],
        },
    }
    fmts = list(updated.get("formats") or [])
    if "gguf" not in fmts:
        fmts.append("gguf")
    updated["formats"] = fmts
    return updated


def _gguf_calibration_inputs(
    recipe: ApplianceRecipe, run_dir: Path, model_path: Path, cal_norm: str
) -> tuple[list[Any] | None, Path | None]:
    from actuator.actuators import quantize

    rows_file: Path | None = None
    split_train = run_dir / "data" / "train.jsonl"
    if split_train.is_file():
        rows_file = split_train
    else:
        if (
            recipe.transform.dataset
            and (cand := Path(str(recipe.transform.dataset)).expanduser()).is_file()
        ):
            rows_file = cand
        elif (run_dir / "receipt.json").is_file():
            rows_file = quantize.training_rows(run_dir)
    if rows_file is None:
        return None, None
    if cal_norm == "assistant-only":
        from actuator.data.rows import validate as validate_rows

        return list(validate_rows(rows_file).rows[: quantize.CALIBRATION_ROWS]), None
    if cal_norm in ("assistant-dense", "assistant-masked"):
        return None, rows_file
    return quantize.calibration_texts(
        model_path, rows_file, chat=quantize.trained_as_chat(run_dir, rows_file, recipe=recipe)
    ), None


def export_stage(
    recipe: ApplianceRecipe, gate: Any, run_dir: Path, trainer: Any, staged: Any = None
) -> dict[str, Any]:
    """Promote or hold back the trained artifact according to *gate.blocks_export*."""
    from actuator.actuators.export import ExportRefused, export_backend_native, inspect_artifact

    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
    }
    if gate.blocks_export:
        from actuator.adapters.trl.appliance import CHECKPOINTS_DIR

        base["note"] = (
            "EXPORT BLOCKED (--strict-gate): a declared check regressed or failed "
            "generation sanity, so no final export directory was promoted."
        )
        kept = []
        retained = {}
        if staged is not None:
            base["kept"] = staged.as_dict()
            kept.append(f"scored weights in {SCORED_EXPORT}/")
            retained[Path(str(staged.path)).name] = {
                "path": str(staged.path),
                "kind": "merged",
                "sha256": staged.digest,
                "digest": staged.digest,
                "held": True,
                "blocked": True,
            }
        if (run_dir / ADAPTER_DIR).is_dir():
            kept.append(f"trained adapter in {ADAPTER_DIR}/")
            if (run_dir / ADAPTER_DIR / "adapter_config.json").is_file():
                ad = inspect_artifact(run_dir / ADAPTER_DIR, format_name="adapter")
                base["adapter_path"], base["adapter_digest"] = str(run_dir / ADAPTER_DIR), ad.digest
                retained[ADAPTER_DIR] = {
                    "path": str(run_dir / ADAPTER_DIR),
                    "kind": "adapter",
                    "sha256": ad.digest,
                    "digest": ad.digest,
                    "held": True,
                    "blocked": True,
                }
        if retained:
            base["retained_artifacts"] = retained
        if kept:
            base["note"] += f" Kept in run folder: {' and '.join(kept)}."
        if staged is not None:
            base["note"] += (
                f" Run `actuator export {run_dir / SCORED_EXPORT} --export-anyway` to "
                "export anyway."
            )
        if recipe.trainer_settings.save_steps and (run_dir / CHECKPOINTS_DIR).is_dir():
            base["note"] += (
                f" Training checkpoints remain in {CHECKPOINTS_DIR}/ for `actuator resume`."
            )
        return base

    target = run_dir / "export-native"
    try:
        if staged is not None:
            if target.exists() or target.is_symlink():
                raise ExportRefused(f"export destination {target} already exists")
            Path(staged.path).replace(target)
            report = replace(staged, path=str(target))
        else:
            model = getattr(trainer, "model", None)
            if model is None:
                base["note"] = "NOT EXPORTED — no trainer model supplied."
                return base
            report = export_backend_native(
                (model, trainer.processing_class), target, exporter=save_model_and_tokenizer
            )
    except ExportRefused as exc:
        return {**base, "note": f"NOT EXPORTED — {exc}", "refused": str(exc)}
    base.update(report.as_dict(), performed=True, formats=[report.format])
    if (run_dir / ADAPTER_DIR).is_dir() and (
        run_dir / ADAPTER_DIR / "adapter_config.json"
    ).is_file():
        ad = inspect_artifact(run_dir / ADAPTER_DIR, format_name="adapter")
        base["adapter_path"], base["adapter_digest"] = str(run_dir / ADAPTER_DIR), ad.digest
        base["retained_artifacts"] = {
            target.name: {
                "path": str(target),
                "kind": "merged",
                "sha256": report.digest,
                "digest": report.digest,
                "held": False,
                "blocked": False,
            },
            ADAPTER_DIR: {
                "path": str(run_dir / ADAPTER_DIR),
                "kind": "adapter",
                "sha256": ad.digest,
                "digest": ad.digest,
                "held": False,
                "blocked": False,
            },
        }
    base["note"] = (
        f"wrote {len(report.files)} backend-native file(s) at {report.path}; artifact "
        f"identity {report.digest}, exporter {report.exporter}."
    )
    return _maybe_export_recipe_gguf(recipe, gate, run_dir, base)


def _mlx_heldout_score(
    reward: str | None, plan: Mapping[str, Any], result: Mapping[str, Any]
) -> HeldoutScore:
    raw = result.get("heldout") or {}
    metric = str(raw.get("metric") or plan.get("metric") or "nll")
    values = raw.get("values")
    passes = {}
    if metric == "reward":
        from actuator.adapters.trl.measure import grade

        samples = int(raw.get("samples") or plan.get("samples") or 1)
        flat = grade(
            str(reward), {**plan, "rows": [r for r in plan["rows"] for _ in range(samples)]}, raw
        )
        groups = [flat[i : i + samples] for i in range(0, len(flat), samples)]
        values = [sum(g) / samples for g in groups]
        passes = heldout_check.pass_at_k(groups)
    return HeldoutScore(
        metric=metric,
        values=tuple(values or ()),
        answers=tuple(raw.get("answers") or ()),
        passes=passes,
        answers_eos=tuple(bool(x) for x in (raw.get("answers_eos") or ())),
        completions=tuple(str(t) for t in raw.get("completions") or ())
        if metric == "reward"
        else (),
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
    )


def resolve_lora_gguf_architecture(
    adapter_dir: Path,
    *,
    model_hint: str | None = None,
    revision_hint: str | None = None,
    training: Mapping[str, Any] | None = None,
) -> str | None:
    from actuator.compress.lora_gguf import _HF_MODEL_TYPE_TO_GGUF_ARCH

    cfg_cands: list[Path] = [
        Path(training[k]).expanduser() / "config.json"
        for k in ("resolved_base_dir", "base_model_path", "snapshot_dir", "model_path")
        if isinstance(training, Mapping)
        and isinstance(training.get(k), str)
        and training[k].strip()
    ]
    base_ref = str(
        (training.get("base_model") if isinstance(training, Mapping) else None) or model_hint or ""
    ).strip()
    revision = (
        str(training["base_model_revision"]).strip()
        if (isinstance(training, Mapping) and training.get("base_model_revision"))
        else (str(revision_hint).strip() if revision_hint else None)
    )
    acfg_p = adapter_dir / "adapter_config.json"
    if acfg_p.is_file():
        try:
            acfg = json.loads(acfg_p.read_text(encoding="utf-8"))
            if isinstance(acfg, Mapping):
                if isinstance(acfg.get("architecture"), str) and acfg["architecture"].strip():
                    return acfg["architecture"].strip()
                if (
                    isinstance(acfg.get("base_model_name_or_path"), str)
                    and acfg["base_model_name_or_path"].strip()
                ):
                    base_ref = acfg["base_model_name_or_path"].strip()
                if isinstance(acfg.get("revision"), str) and acfg["revision"].strip():
                    revision = acfg["revision"].strip()
        except (OSError, ValueError):
            pass
    if not base_ref or not revision:
        sib_p = adapter_dir.parent / "receipt.json"
        if sib_p.is_file():
            try:
                sib = json.loads(sib_p.read_text(encoding="utf-8"))
                sib_tr = sib.get("training") if isinstance(sib, Mapping) else None
                if isinstance(sib_tr, Mapping):
                    base_ref = base_ref or (
                        sib_tr["base_model"].strip()
                        if isinstance(sib_tr.get("base_model"), str)
                        else ""
                    )
                    revision = revision or (
                        sib_tr["base_model_revision"].strip()
                        if isinstance(sib_tr.get("base_model_revision"), str)
                        else None
                    )
            except (OSError, ValueError):
                pass
    if base_ref:
        local_base = Path(base_ref).expanduser()
        if local_base.is_dir() and (local_base / "config.json").is_file():
            cfg_cands.append(local_base / "config.json")
        elif not local_base.exists():
            repo_id, ref_rev = hub_source(base_ref)
            try:
                from huggingface_hub import hf_hub_download

                cfg_cands.append(
                    Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            filename="config.json",
                            revision=ref_rev or revision,
                            local_files_only=True,
                        )
                    )
                )
            except (ImportError, OSError, ValueError):
                pass
    for cp in cfg_cands:
        if not cp.is_file():
            continue
        try:
            cfg = json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, Mapping):
            continue
        mt = (
            str(
                cfg.get("model_type")
                or (
                    cfg["text_config"].get("model_type")
                    if isinstance(cfg.get("text_config"), Mapping)
                    else ""
                )
                or ""
            )
            .strip()
            .lower()
        )
        if mt:
            return _HF_MODEL_TYPE_TO_GGUF_ARCH.get(mt, mt)
    return None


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
    from actuator.actuators.export import export_lora_gguf

    arch = (
        None
        if base_gguf is not None
        else resolve_lora_gguf_architecture(
            adapter_dir, model_hint=model_hint, revision_hint=revision_hint, training=training
        )
    )
    if arch is not None and (adapter_dir / "adapter_config.json").is_file():
        with tempfile.TemporaryDirectory(prefix="actuator_lora_gguf_") as tmp_ad:
            tp = Path(tmp_ad)
            for item in adapter_dir.iterdir():
                if item.name == "adapter_config.json":
                    acfg = json.loads(item.read_text(encoding="utf-8"))
                    acfg.setdefault("architecture", arch)
                    (tp / "adapter_config.json").write_text(
                        json.dumps(acfg, indent=2) + "\n", encoding="utf-8"
                    )
                elif item.is_file():
                    (tp / item.name).symlink_to(item.resolve())
            return export_lora_gguf(tp, out_path, base_gguf=base_gguf, lora_dtype=lora_dtype)
    return export_lora_gguf(adapter_dir, out_path, base_gguf=base_gguf, lora_dtype=lora_dtype)


def _promote_mlx_artifact(
    recipe: ApplianceRecipe,
    gate: Any,
    run_dir: Path,
    staged: Any,
    *,
    is_peft: bool,
    training: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not is_peft:
        exp = export_stage(recipe, gate, run_dir, None, staged)
        return {
            **exp,
            "scored_artifact": str(exp.get("path") or staged.path),
            "scored_artifact_sha256": staged.digest,
        }
    from actuator.actuators.export import ExportRefused

    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
        "scored_artifact": str(staged.path),
        "scored_artifact_sha256": staged.digest,
    }
    if gate.blocks_export:
        from actuator.adapters.mlx import CHECKPOINTS_DIR

        base["kept"] = staged.as_dict()
        base["note"] = (
            "EXPORT BLOCKED (--strict-gate): a declared check regressed or failed "
            f"generation sanity. Kept trained PEFT adapter in {ADAPTER_DIR}/. Run "
            f"`actuator export {staged.path} --export-anyway` to export anyway."
        )
        if recipe.trainer_settings.save_steps and (run_dir / CHECKPOINTS_DIR).is_dir():
            base["note"] += (
                f" Training checkpoints remain in {CHECKPOINTS_DIR}/ for `actuator resume`."
            )
        return base
    target = run_dir / EXPORT_ADAPTER_DIR
    try:
        if target.exists() or target.is_symlink():
            raise ExportRefused(f"export destination {target} already exists")
        Path(staged.path).replace(target)
    except ExportRefused as exc:
        return {**base, "note": f"NOT EXPORTED — {exc}", "refused": str(exc)}
    report = replace(staged, path=str(target))
    if recipe.export_mode == "lora-gguf":
        lora_dtype = (
            getattr(recipe.export, "lora_dtype", "q8_0") if recipe.export is not None else "q8_0"
        )
        gguf_dir = run_dir / "export-lora-gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        rev = (
            str(recipe.model_args.get("revision"))
            if (isinstance(recipe.model_args, Mapping) and recipe.model_args.get("revision"))
            else None
        )
        gr = export_peft_adapter_to_lora_gguf(
            target,
            gguf_dir / f"adapter-{lora_dtype}.gguf",
            lora_dtype=lora_dtype,
            model_hint=recipe.model,
            revision_hint=rev,
            training=training,
        )
        try:
            grel = Path(gr.path).relative_to(run_dir).as_posix()
        except ValueError:
            grel = Path(gr.path).name
        return {
            **base,
            **gr.as_dict(),
            "adapter_path": str(target),
            "adapter_digest": report.digest,
            "lora_gguf_path": gr.path,
            "lora_gguf_sha256": gr.digest,
            "lora_dtype": lora_dtype,
            "performed": True,
            "formats": ["lora-gguf", "adapter"],
            "adapter_eval_certified": bool(gate.certified),
            "certified": False,
            "scored_artifact": str(target),
            "scored_artifact_sha256": report.digest,
            "scored_artifact_matches_delivery": False,
            "retained_artifacts": {
                target.name: {
                    "path": str(target),
                    "kind": "adapter",
                    "sha256": report.digest,
                    "digest": report.digest,
                    "held": False,
                    "blocked": False,
                    "certified": bool(gate.certified),
                    "gate_status": gate.status,
                    "scored": True,
                },
                grel: {
                    "path": gr.path,
                    "kind": "lora-gguf",
                    "sha256": gr.digest,
                    "digest": gr.digest,
                    "held": False,
                    "blocked": False,
                    "certified": False,
                    "gate_status": "indeterminate" if gate.certified else gate.status,
                    "scored": False,
                },
            },
            "note": (
                f"saved GGUF LoRA adapter ({lora_dtype}) at {gr.path}; identity {gr.digest} "
                f"(PEFT adapter evaluated at {target}, sha256={report.digest})."
            ),
        }
    base.update(
        report.as_dict(),
        performed=True,
        formats=["adapter"],
        scored_artifact=str(target),
        scored_artifact_sha256=report.digest,
        note=(
            f"saved PEFT LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
            f"identity {report.digest}."
        ),
    )
    return _maybe_export_recipe_gguf(recipe, gate, run_dir, base)


def _attach_strict_gguf_lora_verdict(
    recipe: ApplianceRecipe, run_dir: Path, res: PipelineResult
) -> None:
    from actuator.audit.receipt import write_receipt
    from actuator.compress._gguf_contracts import read_gguf_base_manifest

    manifest = read_gguf_base_manifest(run_dir / EXPORT_ADAPTER_DIR) or read_gguf_base_manifest(
        run_dir / ADAPTER_DIR
    )
    base_gguf: Path | None = None
    if (manifest is not None) and (manifest.base_gguf_paths):
        cand = Path(manifest.base_gguf_paths[0])
        if cand.is_file():
            base_gguf = cand
    if base_gguf is None:
        local = Path(recipe.model).expanduser()
        if local.is_file() and local.suffix.lower() == ".gguf":
            base_gguf = local
        elif local.is_dir() and recipe.gguf_file and (local / recipe.gguf_file).is_file():
            base_gguf = local / recipe.gguf_file
    lora_gguf_dir = run_dir / "export-lora-gguf"
    lora_ggufs = sorted(lora_gguf_dir.glob("*.gguf")) if lora_gguf_dir.is_dir() else []
    if base_gguf is None or not lora_ggufs:
        return
    from actuator.eval.quantized import judge_lora_gguf

    heldout = (res.receipt or {}).get("heldout") if isinstance(res.receipt, Mapping) else None
    prompts = (
        [
            str(ex["prompt"])
            for ex in (heldout.get("examples") or [])
            if isinstance(ex, Mapping) and ex.get("prompt")
        ]
        if isinstance(heldout, Mapping)
        else []
    )
    verdict = judge_lora_gguf(
        base_gguf, lora_ggufs[0], prompts=prompts or None, output_dir=run_dir / "eval-lora-gguf"
    )
    if res.receipt is not None and res.receipt_path is not None:
        res.receipt["eval_mode"] = "strict"
        res.receipt["quantized_lora_verdict"] = verdict
        write_receipt(run_dir, res.receipt)


def _merge_back(
    recipe: ApplianceRecipe, staged: Any, run_dir: Path, *, base_model: str | None = None
) -> Any:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot
    from actuator.doors.mergekit import merge_onto

    merge = recipe.transform.merge_back
    trained = Path(staged.path)
    effective_base = str(base_model or recipe.model)
    blend = trained.with_name(trained.name + _BLEND)
    merge_onto(
        pinned_snapshot(effective_base, HF_WEIGHTS),
        trained,
        blend,
        method=merge.method,
        weight=merge.weight,
        trained_tokenizer=recipe.trainer_settings.chat_template is not None,
    )
    shutil.rmtree(trained)
    blend.replace(trained)
    adapter = run_dir / ADAPTER_DIR
    if adapter.is_dir():
        shutil.rmtree(adapter)
    return replace(
        inspect_artifact(trained),
        exporter=f"mergekit {merge.method} onto {effective_base} (weight {merge.weight})",
    )
