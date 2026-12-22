"""Checkpointing, callback persistence, advantage computation, and native full-weight I/O for sequential GRPO.

Pure stdlib at import time (lazy ``torch`` / ``safetensors`` / ``peft`` imports inside functions).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._grpo_shared import save_active_adapter_only, validate_lora_for_vllm
from actuator.adapters.trl._seq_grpo_gpu import SEQUENTIAL_STATE_FILENAME, save_sequential_state

logger = logging.getLogger(__name__)
_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_DEFAULT_NATIVE_SHARD_BYTES = 5 * (1024**3)

__all__ = [
    "_cleanup_transient_lora_dirs",
    "_compute_sequential_advantages",
    "_export_policy_for_rollout",
    "_is_exportable_callback",
    "_load_sharded_full_weights",
    "_publish_staged_dir_atomic",
    "_restore_exportable_callbacks",
    "_restore_from_checkpoint",
    "_rotate_checkpoints",
    "_save_native_full_weights",
    "_save_round_checkpoint",
    "_should_save_sequential_checkpoint",
    "_snapshot_exportable_callbacks",
    "_tensor_storage_key",
    "_validate_full_weight_coverage",
]


def _compute_sequential_advantages(
    groups: Sequence[Sequence[Any]], *, scale_rewards: str = "group", eps: float = 1e-6
) -> list[list[float]]:
    """Compute advantages for grouped trajectories supporting ``group``, ``batch``, and ``none``."""
    mode = str(scale_rewards or "group").strip().lower()
    if mode not in ("group", "batch", "none"):
        raise ValueError(
            f"Unsupported scale_rewards={scale_rewards!r}; expected 'group', 'batch', or 'none'."
        )

    def _is_valid(traj: Any) -> bool:
        if not bool(getattr(traj, "ok", True)):
            return False
        rew = getattr(traj, "reward", float("nan"))
        return (
            isinstance(rew, (int, float))
            and not isinstance(rew, bool)
            and math.isfinite(float(rew))
        )

    batch_std = 1.0
    if mode == "batch":
        all_valid = [float(t.reward) for g in groups for t in g if _is_valid(t)]
        if len(all_valid) > 1:
            b_mean = sum(all_valid) / len(all_valid)
            batch_std = math.sqrt(
                max(0.0, sum((r - b_mean) ** 2 for r in all_valid) / len(all_valid))
            )

    results: list[list[float]] = []
    for group in groups:
        valid_rewards = [float(t.reward) for t in group if _is_valid(t)]
        if not valid_rewards:
            for t in group:
                t.advantage = 0.0
            results.append([0.0] * len(group))
            continue
        g_mean = sum(valid_rewards) / len(valid_rewards)
        if mode == "group" and len(valid_rewards) > 1:
            denom_std = math.sqrt(
                max(0.0, sum((r - g_mean) ** 2 for r in valid_rewards) / len(valid_rewards))
            )
        else:
            denom_std = batch_std if mode == "batch" else 1.0

        g_out: list[float] = []
        for t in group:
            if not _is_valid(t):
                adv = 0.0
            else:
                diff = float(t.reward) - g_mean
                adv = (
                    diff
                    if mode == "none"
                    else (0.0 if denom_std < eps else diff / (denom_std + eps))
                )
            t.advantage = float(adv)
            g_out.append(float(adv))
        results.append(g_out)
    return results


def _should_save_sequential_checkpoint(
    *,
    prev_step: int,
    cur_step: int,
    max_steps: int,
    save_strategy: Any,
    save_steps: Any,
    will_stop: bool,
    epoch_wrapped: bool = False,
    epoch_completed: bool = False,
) -> bool:
    """Decide whether to publish a round checkpoint honoring ``save_strategy`` and ``save_steps``."""
    if will_stop or cur_step >= max_steps:
        return True
    strat = str(getattr(save_strategy, "value", save_strategy) or "no").strip().lower()
    if strat == "no":
        return False
    if strat == "epoch":
        return bool(epoch_completed or epoch_wrapped)
    if strat == "steps":
        if save_steps is None or isinstance(save_steps, bool):
            return False
        raw = float(save_steps)
        if not math.isfinite(raw) or raw <= 0.0:
            return False
        cadence = max(1, int(round(raw * max_steps))) if 0.0 < raw < 1.0 else max(1, int(raw))
        return (cur_step % cadence == 0) or (prev_step // cadence < cur_step // cadence)
    return False


def _rotate_checkpoints(
    output_dir: Path, *, save_total_limit: int | None, keep_dir: Path | None = None
) -> list[Path]:
    """Delete oldest ``checkpoint-<N>`` directories exceeding ``save_total_limit``."""
    if (
        save_total_limit is None
        or isinstance(save_total_limit, bool)
        or int(save_total_limit) < 1
        or not output_dir.is_dir()
    ):
        return []
    limit = int(save_total_limit)
    keep_resolved = keep_dir.resolve() if keep_dir is not None else None
    found = sorted(
        (
            (int(m.group(1)), entry)
            for entry in output_dir.iterdir()
            if entry.is_dir() and (m := _CKPT_DIR_RE.match(entry.name))
        ),
        key=lambda item: item[0],
    )
    removed: list[Path] = []
    while len(found) > limit:
        _, oldest = found.pop(0)
        if keep_resolved is not None:
            with contextlib.suppress(OSError):
                if oldest.resolve() == keep_resolved:
                    continue
        shutil.rmtree(oldest, ignore_errors=True)
        removed.append(oldest)
    return removed


def _cleanup_transient_lora_dirs(work_dir: Path) -> None:
    """Remove obsolete transient rollout LoRA export directories/files after rollout stop."""
    if not work_dir.is_dir():
        return
    for round_subdir in work_dir.glob("round_*"):
        lora_dir = round_subdir / "vllm_lora"
        if lora_dir.is_dir():
            shutil.rmtree(lora_dir, ignore_errors=True)
    for transient_gguf in work_dir.glob("round_*_rollout_adapter.gguf"):
        with contextlib.suppress(OSError):
            transient_gguf.unlink()


def _publish_staged_dir_atomic(stage_dir: Path, target_dir: Path) -> None:
    """Atomically publish ``stage_dir`` at ``target_dir`` via ``os.replace``."""
    if not target_dir.exists():
        os.replace(stage_dir, target_dir)
        return
    backup_dir = target_dir.parent / f".old-{target_dir.name}-{uuid.uuid4().hex[:8]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(stage_dir, target_dir)
    except BaseException:
        if not target_dir.exists() and backup_dir.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _is_exportable_callback(cb: Any) -> bool:
    """Whether ``cb`` participates in HF ``ExportableState`` / ``state()`` persistence."""
    if not callable(getattr(cb, "state", None)):
        return False
    tc_mod = sys.modules.get("transformers.trainer_callback")
    exp_cls = getattr(tc_mod, "ExportableState", None) if tc_mod is not None else None
    if exp_cls is not None and isinstance(cb, exp_cls):
        return True
    return any(cls.__name__ == "ExportableState" for cls in type(cb).__mro__) or callable(
        getattr(cb, "load_state", None)
    )


def _snapshot_exportable_callbacks(callbacks: Sequence[Any]) -> dict[str, Any]:
    """Snapshot all ``ExportableState`` callbacks in HF ``TrainerState.stateful_callbacks`` layout."""
    snapshot: dict[str, Any] = {}
    for cb in callbacks:
        if not _is_exportable_callback(cb):
            continue
        cb_name = cb.__class__.__name__
        cb_state = cb.state()
        if cb_name in snapshot:
            if not isinstance(snapshot[cb_name], list):
                snapshot[cb_name] = [snapshot[cb_name]]
            snapshot[cb_name].append(cb_state)
        else:
            snapshot[cb_name] = cb_state
    return snapshot


def _apply_callback_state(cb: Any, cb_data: Any) -> bool:
    if callable(getattr(cb, "load_state", None)):
        cb.load_state(cb_data)
        return True
    if not isinstance(cb_data, Mapping):
        return False
    if "attributes" in cb_data or "args" in cb_data:
        args_map = cb_data.get("args")
        if isinstance(args_map, Mapping):
            for k, v in args_map.items():
                if hasattr(cb, k):
                    setattr(cb, k, v)
        attrs_map = cb_data.get("attributes")
        if isinstance(attrs_map, Mapping):
            for k, v in attrs_map.items():
                setattr(cb, k, v)
            if "control_state" in attrs_map and hasattr(cb, "_restored"):
                cb._restored = False
    else:
        for k, v in cb_data.items():
            setattr(cb, k, v)
    return True


def _restore_exportable_callbacks(
    callbacks: Sequence[Any], saved_callbacks: Mapping[str, Any] | None
) -> int:
    """Restore ``ExportableState`` callbacks in place BEFORE ``on_train_begin``."""
    if not isinstance(saved_callbacks, Mapping) or not saved_callbacks:
        return 0
    restored = 0
    for cb_name, raw_data in saved_callbacks.items():
        entries = raw_data if isinstance(raw_data, list) else [raw_data]
        matches = [
            cb
            for cb in callbacks
            if cb.__class__.__name__ == cb_name and _is_exportable_callback(cb)
        ]
        for cb, cb_data in zip(matches, entries, strict=False):
            if _apply_callback_state(cb, cb_data):
                restored += 1
    return restored


def _validate_full_weight_coverage(
    model: Any, *, missing_keys: Sequence[str], unexpected_keys: Sequence[str], ckpt: Path
) -> None:
    """Enforce 100% full-weight checkpoint key coverage (modulo tied ``lm_head.weight``)."""
    unexpected = sorted(set(unexpected_keys))
    if unexpected:
        raise RuntimeError(
            f"Sequential full-weight checkpoint {ckpt} contains {len(unexpected)} unexpected "
            f"weight key(s) (first 5: {unexpected[:5]}); refusing partial or converted-format weight restore."
        )
    missing = sorted(set(missing_keys))
    if not missing:
        return
    if bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)) and missing == [
        "lm_head.weight"
    ]:
        if callable(getattr(model, "tie_weights", None)):
            model.tie_weights()
        return
    raise RuntimeError(
        f"Sequential full-weight checkpoint {ckpt} is missing {len(missing)} required "
        f"weight key(s) (first 5: {missing[:5]}); refusing incomplete weight restore."
    )


def _tensor_storage_key(tensor: Any) -> int | None:
    with contextlib.suppress(RuntimeError, AttributeError, TypeError):
        return int(tensor.untyped_storage().data_ptr())
    with contextlib.suppress(RuntimeError, AttributeError, TypeError):
        return int(tensor.data_ptr())
    return None


def _prepare_shard_dict(items: list[tuple[str, Any, int]]) -> dict[str, Any]:
    seen_ptrs: set[int] = set()
    out: dict[str, Any] = {}
    for k, t, _ in items:
        ptr = _tensor_storage_key(t)
        if ptr is not None:
            if ptr in seen_ptrs and callable(getattr(t, "clone", None)):
                t = t.clone()
                new_ptr = _tensor_storage_key(t)
                if new_ptr is not None:
                    seen_ptrs.add(new_ptr)
            else:
                seen_ptrs.add(ptr)
        out[k] = t
    return out


def _save_native_full_weights(
    model: Any,
    dest_dir: Path,
    *,
    max_shard_size_bytes: int = _DEFAULT_NATIVE_SHARD_BYTES,
    save_file_fn: Callable[..., Any] | None = None,
) -> str:
    """Save native training ``state_dict()`` directly to safetensors without format conversion."""
    if save_file_fn is None:
        from safetensors.torch import save_file as save_file_fn

    dest_dir.mkdir(parents=True, exist_ok=True)
    for attr in ("config", "generation_config"):
        obj = getattr(model, attr, None)
        if obj is not None and callable(getattr(obj, "save_pretrained", None)):
            obj.save_pretrained(str(dest_dir))

    shard_limit = max(1, int(max_shard_size_bytes))
    shards: list[list[tuple[str, Any, int]]] = []
    cur_shard: list[tuple[str, Any, int]] = []
    cur_bytes = 0
    total_bytes = 0
    for key, val in model.state_dict().items():
        t = val
        for fn_name in ("detach", "cpu", "contiguous"):
            if callable(getattr(t, fn_name, None)):
                t = getattr(t, fn_name)()
        nbytes = (
            int(t.numel()) * int(t.element_size())
            if callable(getattr(t, "numel", None)) and callable(getattr(t, "element_size", None))
            else 0
        )
        total_bytes += nbytes
        if cur_shard and cur_bytes + nbytes > shard_limit:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append((str(key), t, nbytes))
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    if len(shards) <= 1:
        save_file_fn(
            _prepare_shard_dict(shards[0]) if shards else {},
            str(dest_dir / "model.safetensors"),
            metadata={"format": "pt"},
        )
        return "native_state_dict"

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for idx, items in enumerate(shards, start=1):
        shard_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        shard_dict = _prepare_shard_dict(items)
        save_file_fn(shard_dict, str(dest_dir / shard_name), metadata={"format": "pt"})
        for k in shard_dict:
            weight_map[k] = shard_name
    index_doc = {
        "metadata": {"total_size": int(total_bytes), "checkpoint_format": "native_state_dict"},
        "weight_map": weight_map,
    }
    (dest_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return "native_state_dict"


def _load_sharded_full_weights(
    model: Any,
    ckpt: Path,
    *,
    index_path: Path,
    load_safetensors_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Validate and load a sharded full-weight checkpoint with strict 100% key coverage."""
    try:
        index_doc = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Corrupt sharded checkpoint index {index_path}: {exc}") from exc
    weight_map = index_doc.get("weight_map") if isinstance(index_doc, Mapping) else None
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError(f"Sharded checkpoint index {index_path} has missing or empty weight_map.")
    shard_names = sorted({str(name) for name in weight_map.values() if str(name).strip()})
    if not shard_names:
        raise ValueError(f"Sharded checkpoint index {index_path} references zero shard files.")
    missing_files = [name for name in shard_names if not (ckpt / name).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Sharded checkpoint {ckpt} is missing shard file(s): {', '.join(missing_files)}"
        )

    expected_keys = set(model.state_dict().keys())
    loaded_keys: set[str] = set()
    unexpected_keys: set[str] = set()
    for shard_name in shard_names:
        shard_path = ckpt / shard_name
        if shard_path.suffix == ".safetensors":
            loader = load_safetensors_fn
            if loader is None:
                from safetensors.torch import load_file as loader
            shard_sd = loader(str(shard_path), device="cpu")
        else:
            import torch

            shard_sd = torch.load(shard_path, map_location="cpu", weights_only=True)
        load_res = model.load_state_dict(shard_sd, strict=False)
        unexpected_keys.update(getattr(load_res, "unexpected_keys", ()))
        loaded_keys.update(shard_sd.keys())
        del shard_sd

    declared_missing = sorted(set(weight_map.keys()) - loaded_keys)
    if declared_missing:
        raise RuntimeError(
            f"Sharded checkpoint {ckpt} index declared {len(declared_missing)} key(s) absent "
            f"from shard files (first 5: {declared_missing[:5]})."
        )
    _validate_full_weight_coverage(
        model,
        missing_keys=sorted(expected_keys - loaded_keys),
        unexpected_keys=sorted(unexpected_keys),
        ckpt=ckpt,
    )


def _write_gguf_manifest_if_present(unwrapped: Any, dest: Path) -> None:
    base_m = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    manifest = getattr(base_m, "_actuator_gguf_manifest", None) or getattr(
        unwrapped, "_actuator_gguf_manifest", None
    )
    if manifest is not None:
        from actuator.compress._gguf_contracts import write_gguf_base_manifest

        write_gguf_base_manifest(dest, manifest)


def _export_policy_for_rollout(
    trainer: Any, round_dir: Path, *, round_idx: int
) -> tuple[Path | None, bool]:
    from accelerate.utils import is_peft_model

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    is_vllm = (
        str(trainer.sequential_config.rollout_backend_kind or "vllm").strip().lower() == "vllm"
    )
    if is_peft_model(unwrapped):
        if is_vllm:
            validate_lora_for_vllm(unwrapped, fallback_rank=trainer.sequential_config.lora_r)
        dest = save_active_adapter_only(unwrapped, round_dir / "vllm_lora")
        _write_gguf_manifest_if_present(unwrapped, dest)
        return dest, True

    if trainer.state.global_step == 0 and round_idx == 1:
        return None, False
    out_dir = Path(trainer.args.output_dir)
    dest = out_dir / "_sequential_policy_weights"
    stage_dest = out_dir / f".tmp-seq-policy-{uuid.uuid4().hex[:8]}"
    stage_dest.mkdir(parents=True, exist_ok=True)
    try:
        unwrapped.save_pretrained(str(stage_dest), safe_serialization=True)
        if trainer.processing_class is not None and hasattr(
            trainer.processing_class, "save_pretrained"
        ):
            trainer.processing_class.save_pretrained(str(stage_dest))
        _publish_staged_dir_atomic(stage_dest, dest)
    except BaseException:
        shutil.rmtree(stage_dest, ignore_errors=True)
        raise
    return dest, False


def _save_round_checkpoint(
    trainer: Any,
    *,
    completed_rounds: int,
    cursor: int,
    order: list[int],
    rng: random.Random,
    round_history: list[dict[str, Any]],
    stopped_after_round: int | None,
    work_dir: Path | None = None,
) -> Path:
    import torch
    from accelerate.utils import is_peft_model

    out_dir = Path(trainer.args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step = int(trainer.state.global_step)
    ckpt_dir = out_dir / f"checkpoint-{step}"
    stage_dir = out_dir / f".tmp-checkpoint-{step}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        if is_peft_model(unwrapped):
            save_active_adapter_only(unwrapped, stage_dir)
            _write_gguf_manifest_if_present(unwrapped, stage_dir)
            ckpt_format = "peft_adapter"
        else:
            ckpt_format = _save_native_full_weights(unwrapped, stage_dir)
        if trainer.processing_class is not None and hasattr(
            trainer.processing_class, "save_pretrained"
        ):
            trainer.processing_class.save_pretrained(str(stage_dir))
        if trainer.optimizer is not None:
            torch.save(trainer.optimizer.state_dict(), stage_dir / "optimizer.pt")
        if trainer.lr_scheduler is not None:
            torch.save(trainer.lr_scheduler.state_dict(), stage_dir / "scheduler.pt")

        cb_list = getattr(getattr(trainer, "callback_handler", None), "callbacks", ()) or ()
        saved_callbacks = _snapshot_exportable_callbacks(cb_list)
        trainer.state.stateful_callbacks = dict(saved_callbacks)
        trainer.state.save_to_json(str(stage_dir / "trainer_state.json"))

        rng_v, rng_internal, rng_gauss = rng.getstate()
        backend_kind = str(trainer.sequential_config.rollout_backend_kind or "vllm").strip().lower()
        save_sequential_state(
            stage_dir,
            {
                "vllm_mode": "sequential" if backend_kind == "vllm" else None,
                "rollout_backend_kind": backend_kind,
                "checkpoint_format": ckpt_format,
                "completed_rounds": int(completed_rounds),
                "global_step": step,
                "cursor": int(cursor),
                "order": [int(i) for i in order],
                "rng_state": [int(rng_v), [int(x) for x in rng_internal], rng_gauss],
                "tokens_seen": int(trainer._tokens_seen),
                "stopped_after_round": stopped_after_round,
                "stateful_callbacks": saved_callbacks,
                "round_history": list(round_history),
            },
        )
        _publish_staged_dir_atomic(stage_dir, ckpt_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    _rotate_checkpoints(
        out_dir, save_total_limit=getattr(trainer.args, "save_total_limit", None), keep_dir=ckpt_dir
    )
    if work_dir is not None:
        _cleanup_transient_lora_dirs(work_dir)
    return ckpt_dir


def _restore_model_weights(unwrapped: Any, ckpt: Path, device: Any) -> None:
    import torch
    from accelerate.utils import is_peft_model

    if is_peft_model(unwrapped):
        if not (
            (ckpt / "adapter_model.safetensors").is_file() or (ckpt / "adapter_model.bin").is_file()
        ):
            raise FileNotFoundError(
                f"Sequential resume checkpoint {ckpt} is missing LoRA adapter weights "
                "(expected adapter_model.safetensors or adapter_model.bin)."
            )
        from peft import load_peft_weights, set_peft_model_state_dict

        active_name = (
            unwrapped.active_adapters[0]
            if getattr(unwrapped, "active_adapters", None)
            else "default"
        )
        set_peft_model_state_dict(unwrapped, load_peft_weights(str(ckpt)), adapter_name=active_name)
        return

    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (ckpt / idx_name).is_file():
            _load_sharded_full_weights(unwrapped, ckpt, index_path=ckpt / idx_name)
            unwrapped.to(device)
            return
    if (ckpt / "model.safetensors").is_file():
        from safetensors.torch import load_file

        sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
    elif (ckpt / "pytorch_model.bin").is_file():
        sd = torch.load(ckpt / "pytorch_model.bin", map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Sequential resume checkpoint {ckpt} is missing model weights "
            "(expected model.safetensors, pytorch_model.bin, or sharded index.json)."
        )
    load_res = unwrapped.load_state_dict(sd, strict=False)
    _validate_full_weight_coverage(
        unwrapped,
        missing_keys=getattr(load_res, "missing_keys", ()),
        unexpected_keys=getattr(load_res, "unexpected_keys", ()),
        ckpt=ckpt,
    )
    unwrapped.to(device)


def _restore_optimizer_and_scheduler(trainer: Any, ckpt: Path, device: Any) -> None:
    import torch

    if trainer.optimizer is not None:
        opt_file = ckpt / "optimizer.pt"
        if opt_file.is_file():
            trainer.optimizer.load_state_dict(
                torch.load(opt_file, map_location="cpu", weights_only=False)
            )
            inner_opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
            opt_defaults = getattr(inner_opt, "defaults", None)
            keep_step_cpu = not bool(
                isinstance(opt_defaults, Mapping)
                and (opt_defaults.get("fused") or opt_defaults.get("capturable"))
            )
            for p_state in trainer.optimizer.state.values():
                if not isinstance(p_state, dict):
                    continue
                for k, v in list(p_state.items()):
                    if not isinstance(v, torch.Tensor):
                        continue
                    p_state[k] = (
                        (v.to("cpu") if v.device.type != "cpu" else v)
                        if (k == "step" and v.ndim == 0 and keep_step_cpu)
                        else v.to(device)
                    )
    if trainer.lr_scheduler is not None:
        sch_file = ckpt / "scheduler.pt"
        if sch_file.is_file():
            trainer.lr_scheduler.load_state_dict(
                torch.load(sch_file, map_location="cpu", weights_only=False)
            )


def _restore_from_checkpoint(
    trainer: Any, checkpoint_path: str | Path, *, n_rows: int, device: Any
) -> tuple[int, int, list[int], random.Random | None, list[dict[str, Any]]]:
    ckpt = Path(checkpoint_path)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Sequential resume checkpoint not found: {ckpt}")
    _restore_model_weights(trainer.accelerator.unwrap_model(trainer.model), ckpt, device)
    _restore_optimizer_and_scheduler(trainer, ckpt, device)

    ts_doc: dict[str, Any] = {}
    state_file = ckpt / "trainer_state.json"
    if state_file.is_file():
        loaded_ts = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(loaded_ts, dict):
            ts_doc = loaded_ts
            trainer.state.global_step = int(ts_doc.get("global_step", trainer.state.global_step))
            if isinstance(ts_doc.get("log_history"), list):
                trainer.state.log_history = list(ts_doc["log_history"])

    seq_file = ckpt / SEQUENTIAL_STATE_FILENAME
    if not seq_file.is_file():
        raise FileNotFoundError(
            f"Sequential resume checkpoint {ckpt} is missing {SEQUENTIAL_STATE_FILENAME}."
        )
    try:
        seq_state = json.loads(seq_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(
            f"Corrupt {SEQUENTIAL_STATE_FILENAME} in checkpoint {ckpt}: {exc}"
        ) from exc
    if not isinstance(seq_state, dict):
        raise ValueError(
            f"Corrupt {SEQUENTIAL_STATE_FILENAME} in checkpoint {ckpt}: expected JSON object."
        )
    for req_key in ("completed_rounds", "global_step", "cursor", "order"):
        if req_key not in seq_state:
            raise ValueError(
                f"Corrupt {SEQUENTIAL_STATE_FILENAME} in checkpoint {ckpt}: missing {req_key!r}."
            )

    saved_callbacks = seq_state.get("stateful_callbacks")
    if not isinstance(saved_callbacks, Mapping):
        saved_callbacks = ts_doc.get("stateful_callbacks")
    if isinstance(saved_callbacks, Mapping) and saved_callbacks:
        trainer.state.stateful_callbacks = dict(saved_callbacks)
        _restore_exportable_callbacks(
            getattr(getattr(trainer, "callback_handler", None), "callbacks", ()) or (),
            saved_callbacks,
        )

    completed_rounds = int(seq_state["completed_rounds"])
    trainer.state.global_step = int(seq_state["global_step"])
    trainer._tokens_seen = int(seq_state.get("tokens_seen", 0))
    cursor = int(seq_state["cursor"])
    saved_order = [int(i) for i in seq_state["order"]]
    if len(saved_order) != n_rows or sorted(saved_order) != list(range(n_rows)):
        saved_order = list(range(n_rows))
        cursor = 0
    rng: random.Random | None = None
    raw_rng = seq_state.get("rng_state")
    if isinstance(raw_rng, list) and len(raw_rng) == 3:
        rng = random.Random()
        rng.setstate((int(raw_rng[0]), tuple(int(x) for x in raw_rng[1]), raw_rng[2]))
    return completed_rounds, cursor, saved_order, rng, list(seq_state.get("round_history") or ())
