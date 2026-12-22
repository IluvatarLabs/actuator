"""Artifact saving, scratch cleanup, FSDP gather, model placement, and probe generation helpers."""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_data import _classes, _images
from actuator.adapters.trl._appliance_load import _model_options, experts_held, merged_dtype
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack
from actuator.recipes.schema import ApplianceRecipe

MAX_NEW_TOKENS = 24


@dataclass(frozen=True)
class _SaveArtifactCallbacks:
    merge_lora: Callable[..., Any]
    drop_page_cache: Callable[[str, Mapping[str, Any]], Any]
    export_backend_native: Callable[..., Any]
    save_model_and_tokenizer: Callable[[tuple[Any, Any], Path], None]
    adapter_dir_name: str
    export_adapter_dir_name: str
    scored_export_name: str


def run_profile(model: Any, seed: int = 0) -> RuntimeProfile:
    """Build a greedy :class:`RuntimeProfile` matching ``model``'s device and dtype."""
    from importlib.metadata import version

    dtype = str(model.dtype).removeprefix("torch.")
    return RuntimeProfile(
        version("transformers"),
        model.device.type,
        dtype,
        MAX_NEW_TOKENS,
        apply_chat_template=False,
        seed=seed,
    )


def saved_dir(trainer: Any) -> Path:
    """Return the scratch folder where :func:`gather_sharded` and :func:`gather_adapter` write."""
    return Path(getattr(trainer, "actuator_scratch", trainer.args.output_dir))


def discard_scratch(trainer: Any) -> None:
    """Tear down runtime hooks/workers, remove scratch directory, and flush progress rows."""
    from actuator.adapters.trl.progress import ROWS

    model = getattr(trainer, "model", None)
    if model is not None:
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath.layer_stream import uninstall_layer_stream

            uninstall_layer_stream(model, restore=False)
    if model is not None and getattr(trainer, "actuator_moe_chunk", None) is not None:
        from actuator.adapters.trl.fastpath import unpatch_chunked_moe_mlp

        with contextlib.suppress(Exception):
            unpatch_chunked_moe_mlp(model)
    if model is not None and (
        getattr(model, "_actuator_actgra_uninstall", None) is not None
        or getattr(model, "_actuator_actgra_prepared", None) is not None
        or getattr(trainer, "actuator_custom_optim", None) == "actgra"
    ):
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath.actgra import uninstall_actgra

            uninstall_actgra(model)
    with contextlib.suppress(Exception):
        from actuator.adapters.trl.vllm_shared import close_shared_vllm

        close_shared_vllm(trainer)
    rollout_worker = getattr(trainer, "rollout_worker", None)
    if rollout_worker is not None and callable(getattr(rollout_worker, "stop", None)):
        with contextlib.suppress(Exception):
            rollout_worker.stop()
    close_fn = getattr(trainer, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()
    try:
        trainer.actuator_scratch_finalizer()
    finally:
        ROWS.flush()


def gather_sharded(trainer: Any, recipe: ApplianceRecipe, *, writer: bool) -> Any:
    """Gather an FSDP full fine-tune onto rank-0 CPU via ``trainer.save_model`` and reload."""
    saved = str(saved_dir(trainer))
    trainer.save_model(saved)
    if not writer:
        return None
    loader, _ = _classes(recipe, images=_images(recipe))
    return loader.from_pretrained(saved, **_model_options(recipe))


def gather_adapter(trainer: Any, *, writer: bool) -> None:
    """Gather only trainable FSDP LoRA parameters onto rank-0 CPU and save the adapter."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    model = trainer.model
    trained = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    state = get_model_state_dict(model, options=trained)
    if writer:
        model.save_pretrained(str(saved_dir(trainer)), state_dict=state)


def place(model: Any, device: str, dtype: str | None) -> Any:
    """Move ``model`` onto ``device`` in ``dtype`` (preserving dtype when ``None``)."""
    import torch

    return model.to(device=device, dtype=getattr(torch, dtype) if dtype else None)


def generate_with(
    model: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    *,
    profile: RuntimeProfile | None = None,
) -> dict[str, list[str]]:
    """Score an already-loaded model across ``packs`` via ``generate_rows``."""
    from transformers import ProcessorMixin

    from actuator.adapters.inference.transformers import generate_rows
    from actuator.adapters.loading import bind_hybrid_kernels

    bind_hybrid_kernels(model)
    if isinstance(tokenizer, ProcessorMixin):
        tokenizer = tokenizer.tokenizer
    profile = profile or run_profile(model)
    selected = replace(
        profile, grammar_schemas={k: v for k, v in profile.grammar_schemas.items() if k in packs}
    )
    rows, _timing = generate_rows(model, tokenizer, packs, selected)
    return {name: [r["completion"] for r in rows if r["pack"] == name] for name in packs}


def probe_score_callback(
    trainer: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    items: Mapping[str, Sequence[int]],
    *,
    every: int,
    path: Path | None,
    profile: RuntimeProfile | None = None,
) -> Any:
    """Score declared probe subsets every ``every`` optimizer steps."""
    from actuator.adapters.trl.progress import ROWS, RowsCallback

    subsets = {
        name: replace(packs[name], prompts=tuple(packs[name].prompts[i] for i in indices))
        for name, indices in items.items()
    }
    options = {"profile": profile} if profile is not None else {}

    class _ProbeScores(RowsCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every:
                return control
            seconds = time.perf_counter() - self.started
            completions = generate_with(trainer.model, tokenizer, subsets, **options)
            if path is None:
                return control
            rows = [
                {
                    "step": state.global_step,
                    "probe": name,
                    "items": list(items[name]),
                    "per_probe": list(pack.score(completions[name]).per_probe),
                    "wall_seconds": seconds,
                }
                for name, pack in subsets.items()
            ]
            ROWS.put(path, "".join(json.dumps(row) + "\n" for row in rows))
            return control

    return _ProbeScores()


def quiet_backend_logging() -> None:
    """Silence transformers' own narration while leaving Actuator's warnings untouched."""
    import transformers

    transformers.utils.logging.set_verbosity_error()


def _save_lora_gguf_artifact(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    *,
    run_dir: Path,
    gguf_manifest: Any,
    callbacks: _SaveArtifactCallbacks,
    save_with_manifest: Callable[[tuple[Any, Any], Path], None],
    base: dict[str, Any],
) -> dict[str, Any]:
    """Export both PEFT adapter and llama.cpp ``--lora`` GGUF adapter."""
    from actuator.actuators.export import export_lora_gguf

    adapter_target = run_dir / callbacks.export_adapter_dir_name
    adapter_report = callbacks.export_backend_native(
        (model, tokenizer), adapter_target, exporter=save_with_manifest
    )
    lora_dtype = (
        getattr(recipe.export, "lora_dtype", "q8_0") if recipe.export is not None else "q8_0"
    )
    gguf_out_dir = run_dir / "export-lora-gguf"
    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    gguf_out_path = gguf_out_dir / f"adapter-{lora_dtype}.gguf"
    base_gguf = (
        gguf_manifest.base_gguf_paths[0]
        if gguf_manifest is not None and gguf_manifest.base_gguf_paths
        else None
    )
    if base_gguf is not None:
        from actuator.eval.quantized import resolve_complete_gguf_shards

        base_gguf = str(
            resolve_complete_gguf_shards(
                base_gguf, manifest_paths=gguf_manifest.base_gguf_paths, check_header=True
            )[0]
        )
    gguf_report = export_lora_gguf(
        adapter_target,
        gguf_out_path,
        manifest=gguf_manifest,
        base_gguf=base_gguf,
        lora_dtype=lora_dtype,
    )
    base.update(gguf_report.as_dict())
    base["adapter_path"] = str(adapter_target)
    base["adapter_digest"] = adapter_report.digest
    base["lora_gguf_path"] = gguf_report.path
    base["lora_dtype"] = lora_dtype
    base["performed"] = True
    base["formats"] = ["lora-gguf", "adapter"]
    base["note"] = (
        f"saved GGUF LoRA adapter ({lora_dtype}) at {gguf_report.path}; "
        f"identity {gguf_report.digest} "
        f"(PEFT adapter + base manifest at {adapter_target})."
    )
    return base


def _save_single_process_artifact(
    recipe: ApplianceRecipe,
    trainer: Any,
    tokenizer: Any,
    *,
    run_dir: Path,
    export_mode: str,
    gate: Any,
    callbacks: _SaveArtifactCallbacks,
) -> dict[str, Any]:
    """Save adapter or merged/full weights from the unified single-process run."""
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    for candidate in (model, base_model):
        if candidate is not None and (
            getattr(candidate, "_actuator_actgra_uninstall", None) is not None
            or getattr(candidate, "_actuator_actgra_prepared", None) is not None
            or getattr(trainer, "actuator_custom_optim", None) == "actgra"
        ):
            from actuator.adapters.trl.fastpath.actgra import uninstall_actgra

            uninstall_actgra(candidate)
    gguf_manifest = getattr(base_model, "_actuator_gguf_manifest", None) or getattr(
        model, "_actuator_gguf_manifest", None
    )
    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
    }

    def _save_with_manifest(pair: tuple[Any, Any], dest_dir: Path) -> None:
        callbacks.save_model_and_tokenizer(pair, dest_dir)
        if gguf_manifest is not None:
            from actuator.compress._gguf_contracts import write_gguf_base_manifest

            write_gguf_base_manifest(dest_dir, gguf_manifest)

    if gate.blocks_export:
        kept_dir = run_dir / (
            callbacks.adapter_dir_name if recipe.lora is not None else callbacks.scored_export_name
        )
        report = callbacks.export_backend_native(
            (model, tokenizer), kept_dir, exporter=_save_with_manifest
        )
        base["kept"] = report.as_dict()
        base["note"] = (
            f"EXPORT BLOCKED (--strict-gate): artifact kept at {kept_dir} for inspection "
            f"(`actuator export {kept_dir} --export-anyway`)."
        )
        return base

    if recipe.lora is not None and export_mode == "lora-gguf":
        return _save_lora_gguf_artifact(
            recipe,
            model,
            tokenizer,
            run_dir=run_dir,
            gguf_manifest=gguf_manifest,
            callbacks=callbacks,
            save_with_manifest=_save_with_manifest,
            base=base,
        )

    if recipe.lora is not None and export_mode == "adapter":
        report = callbacks.export_backend_native(
            (model, tokenizer),
            run_dir / callbacks.export_adapter_dir_name,
            exporter=_save_with_manifest,
        )
        base.update(report.as_dict())
        base["performed"] = True
        base["formats"] = ["adapter"]
        base["note"] = (
            f"saved LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
            f"identity {report.digest}."
        )
        return base

    if recipe.lora is not None:
        _save_with_manifest((model, tokenizer), run_dir / callbacks.adapter_dir_name)
        if gguf_manifest is not None:
            report = callbacks.export_backend_native(
                (model, tokenizer),
                run_dir / callbacks.export_adapter_dir_name,
                exporter=_save_with_manifest,
            )
            base.update(report.as_dict())
            base["performed"] = True
            base["formats"] = ["adapter"]
            base["note"] = (
                f"saved packed-GGUF LoRA adapter at {report.path} (16-bit merge is unavailable "
                f"without a 16-bit base; run `actuator export {report.path} --lora-gguf --out <dir>` "
                "or `--export lora-gguf` for a llama.cpp --lora GGUF adapter)."
            )
            return base
        held4 = (
            recipe.quantization is not None
            or getattr(model, "is_loaded_in_4bit", False)
            or experts_held(model)[0] > 0
        )
        if held4:
            report = callbacks.export_backend_native(
                (model, tokenizer),
                run_dir / callbacks.export_adapter_dir_name,
                exporter=callbacks.save_model_and_tokenizer,
            )
            base.update(report.as_dict())
            base["performed"] = True
            base["formats"] = ["adapter"]
            base["note"] = (
                f"saved 4-bit QLoRA adapter at {report.path} (run "
                f"`actuator export {report.path} --merged --out <dir>` or "
                f"`--verify-export --export merged` for a merged 16-bit checkpoint)."
            )
            return base
        if getattr(trainer, "optimizer", None) is not None:
            trainer.optimizer.state.clear()
        from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

        shared_handle = get_shared_vllm_handle(model)
        if shared_handle is not None:
            shared_handle.release()
        model = callbacks.merge_lora(model, merged_dtype(recipe))

    from actuator.adapters.trl.graft import fold_graft_branches, has_graft_branches

    if has_graft_branches(model):
        if getattr(trainer, "optimizer", None) is not None:
            if hasattr(trainer.optimizer, "zero_grad"):
                trainer.optimizer.zero_grad(set_to_none=True)
            trainer.optimizer.state.clear()
            if hasattr(trainer.optimizer, "param_groups"):
                trainer.optimizer.param_groups.clear()
        base["graft_fold"] = fold_graft_branches(model)

    callbacks.drop_page_cache(recipe.model, recipe.model_args)
    report = callbacks.export_backend_native(
        (model, tokenizer), run_dir / "export-native", exporter=callbacks.save_model_and_tokenizer
    )
    base.update(report.as_dict())
    base["performed"] = True
    base["formats"] = [report.format]
    base["note"] = (
        f"wrote {len(report.files)} model file(s) at {report.path}; identity {report.digest}."
    )
    return base
