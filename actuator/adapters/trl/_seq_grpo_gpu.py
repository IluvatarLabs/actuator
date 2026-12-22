"""Physical GPU identity, VRAM teardown verification, pause/resume hooks, and state I/O for sequential GRPO.

Pure stdlib at import time (zero top-level ``torch``, ``transformers``, ``trl``, or ``vllm`` imports).
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from actuator.io.atomic import atomic_write_json
from actuator.runtime._process import normalize_gpu_uuid

logger = logging.getLogger(__name__)
SEQUENTIAL_STATE_FILENAME = "sequential_state.json"

__all__ = [
    "PauseHook",
    "ResumeHook",
    "RolloutBackend",
    "SEQUENTIAL_STATE_FILENAME",
    "SequentialRolloutRequest",
    "SequentialRolloutResult",
    "TrainerPauseState",
    "_extract_reference_answer",
    "_get_layer_stream_handle",
    "_has_bnb_quant_state",
    "_has_prevent_device_move",
    "_judge_max_model_len",
    "_move_bnb_aware",
    "_nvml_cuda_uuid",
    "_query_gpu_compute_pids_with_status",
    "_query_pid_gpu_used_gib",
    "_resolve_model_exec_device",
    "_teardown_is_verified_clear",
    "_verify_backend_stop",
    "load_sequential_state",
    "pause_trainer_for_rollout",
    "query_gpu_compute_pids",
    "query_gpu_used_gib",
    "resolve_physical_gpu_identity",
    "resume_trainer_after_rollout",
    "save_sequential_state",
    "verify_gpu_vram_clear",
]


def _nvml_cuda_uuid(raw: str | None) -> str | None:
    """Return NVML/CUDA-compatible uppercase ``GPU-<uuid>`` string, or ``None``."""
    norm = normalize_gpu_uuid(raw)
    return f"GPU-{norm[4:]}" if norm is not None else None


def resolve_physical_gpu_identity(logical_device: int = 0) -> tuple[int, str | None]:
    """Resolve ``(physical_index, normalized_uuid)`` for ``logical_device``."""
    gpu_uuid: str | None = None
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                raw_uuid = getattr(torch.cuda.get_device_properties(logical_device), "uuid", None)
                if raw_uuid is not None:
                    gpu_uuid = normalize_gpu_uuid(str(raw_uuid))
        except (RuntimeError, OSError, AttributeError) as exc:
            logger.debug("torch CUDA UUID lookup failed: %s", exc)
            gpu_uuid = None

    if gpu_uuid is not None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                stderr=subprocess.PIPE,
                text=True,
                timeout=10.0,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if (
                    len(parts) >= 2
                    and normalize_gpu_uuid(parts[1]) == gpu_uuid
                    and parts[0].isdigit()
                ):
                    return int(parts[0]), gpu_uuid
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("nvidia-smi UUID mapping unavailable: %s", exc)

    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_vis:
        tokens = [tok.strip() for tok in raw_vis.split(",") if tok.strip()]
        if 0 <= logical_device < len(tokens):
            tok = tokens[logical_device]
            if tok.isdigit():
                return int(tok), gpu_uuid
            if tok.lower().startswith("gpu-"):
                return int(logical_device), normalize_gpu_uuid(tok)
    return int(logical_device), gpu_uuid


def query_gpu_used_gib(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> tuple[float | None, str]:
    """Return ``(used_gib, source)`` for the target physical GPU safely across NVML quirks."""
    target_uuid = normalize_gpu_uuid(gpu_uuid)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            row_idx = int(parts[0]) if parts[0].isdigit() else None
            row_uuid = normalize_gpu_uuid(parts[1])
            if (target_uuid is not None and row_uuid == target_uuid) or (
                target_uuid is None and row_idx == int(gpu_index)
            ):
                return float(parts[2]) / 1024.0, "nvidia-smi"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.debug("nvidia-smi memory.used query failed: %s", exc)

    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(torch.cuda.current_device())
                return (total_b - free_b) / float(1024**3), "torch_cuda_mem_get_info"
        except (RuntimeError, OSError, AttributeError) as exc:
            logger.debug("torch.cuda.mem_get_info query failed: %s", exc)
    return None, "unavailable"


def _query_gpu_compute_pids_with_status(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> tuple[list[int] | None, str]:
    """Return ``(pids, source)`` via ``nvidia-smi``; ``pids`` is ``None`` when unavailable."""
    target_uuid = normalize_gpu_uuid(gpu_uuid)
    if target_uuid is None:
        _, target_uuid = resolve_physical_gpu_identity(gpu_index)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        pids: list[int] = []
        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
                return None, "malformed"
            row_uuid = normalize_gpu_uuid(parts[0])
            if row_uuid is None:
                return None, "malformed"
            if target_uuid is None or row_uuid == target_uuid:
                pids.append(int(parts[1]))
        return pids, "nvidia-smi"
    except FileNotFoundError:
        return None, "not_found"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi compute-apps query failed: %s", exc)
        return None, "unavailable"


def query_gpu_compute_pids(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> list[int] | None:
    """Return active CUDA compute PIDs on the target GPU via ``nvidia-smi``, or ``None``."""
    pids, _ = _query_gpu_compute_pids_with_status(gpu_index, gpu_uuid=gpu_uuid)
    return pids


def _query_pid_gpu_used_gib(
    pid: int,
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> float | None:
    """Best-effort NVML / ``nvidia-smi`` VRAM used by a single process on ``gpu_index`` (GiB)."""
    target_pid = int(pid)
    try:
        pynvml = importlib.import_module("pynvml")
        pynvml.nvmlInit()
        try:
            nvml_uuid = _nvml_cuda_uuid(gpu_uuid)
            handle = (
                pynvml.nvmlDeviceGetHandleByUUID(nvml_uuid.encode("utf-8"))
                if nvml_uuid
                else pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))
            )
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            total_b = sum(int(p.usedGpuMemory or 0) for p in procs if int(p.pid) == target_pid)
            if total_b > 0:
                return total_b / float(1024**3)
        finally:
            pynvml.nvmlShutdown()
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        logger.debug("pynvml per-PID query unavailable: %s", exc)

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        want_uuid = gpu_uuid.lower() if gpu_uuid else None
        total_mib = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            if want_uuid is not None and parts[0].lower() != want_uuid:
                continue
            if int(parts[1]) == target_pid:
                with contextlib.suppress(ValueError):
                    total_mib += float(parts[2])
        if total_mib > 0.0:
            return total_mib / 1024.0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi per-PID query unavailable: %s", exc)
    return None


def _teardown_is_verified_clear(report: Any) -> bool:
    """Whether a stop-and-swap backend teardown report explicitly verified clean GPU release."""
    return (
        isinstance(report, Mapping)
        and report.get("cleared") is True
        and report.get("verified") is True
    )


def verify_gpu_vram_clear(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
    max_used_gib: float = 2.0,
    allowed_pids: Collection[int] = (),
    timeout_s: float = 60.0,
    poll_interval_s: float = 1.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Wait until no external GPU processes remain and VRAM drops below ``max_used_gib``."""
    allowed = {int(pid) for pid in allowed_pids}
    deadline = time.monotonic() + float(timeout_s)

    while True:
        used_gib, src = query_gpu_used_gib(gpu_index, gpu_uuid=gpu_uuid)
        pids, pids_src = _query_gpu_compute_pids_with_status(gpu_index, gpu_uuid=gpu_uuid)
        extra_pids = None if pids is None else [pid for pid in pids if pid not in allowed]

        if used_gib is not None and extra_pids is not None:
            if not extra_pids and used_gib <= float(max_used_gib):
                return {
                    "gpu_index": int(gpu_index),
                    "used_gib": round(used_gib, 3),
                    "source": src,
                    "leaked_pids": [],
                    "cleared": True,
                    "verified": True,
                }
        elif pids_src == "not_found" or time.monotonic() >= deadline:
            if strict:
                raise RuntimeError(
                    f"GPU {gpu_index} teardown could not be verified "
                    f"(vram_source={src}, compute_pids_source={pids_src}, used_gib={used_gib}). "
                    "Refusing to continue without verified GPU release."
                )
            return {
                "gpu_index": int(gpu_index),
                "used_gib": round(used_gib, 3) if used_gib is not None else None,
                "source": src,
                "leaked_pids": extra_pids,
                "cleared": False,
                "verified": False,
            }

        if time.monotonic() >= deadline:
            used_desc = f"{used_gib:.3f} GiB" if used_gib is not None else "unavailable"
            if strict:
                raise RuntimeError(
                    f"GPU {gpu_index} failed clean teardown within {timeout_s:.1f}s "
                    f"(used={used_desc} vs limit {max_used_gib:.2f} GiB via {src}; "
                    f"compute_pids_source={pids_src}; leaked_pids={extra_pids}). "
                    "Refusing to continue with leaked or unverified GPU state."
                )
            return {
                "gpu_index": int(gpu_index),
                "used_gib": round(used_gib, 3) if used_gib is not None else None,
                "source": src,
                "leaked_pids": extra_pids,
                "cleared": False,
                "verified": False,
            }
        time.sleep(float(poll_interval_s))


def _verify_backend_stop(
    gpu_index: int,
    gpu_uuid: str | None,
    baseline_used_gib: float | None,
    preexisting_pids: Collection[int],
    *,
    verify_vram: bool,
    allowed_pids: Collection[int] | None,
    vram_tolerance_gib: float,
) -> dict[str, Any]:
    if not verify_vram:
        return {
            "gpu_index": int(gpu_index),
            "leaked_pids": None,
            "cleared": False,
            "verified": False,
        }
    allowed = (set(preexisting_pids) | {os.getpid()}) if allowed_pids is None else set(allowed_pids)
    limit = max(2.0, float(baseline_used_gib or 0.0) + float(vram_tolerance_gib))
    return verify_gpu_vram_clear(
        gpu_index,
        gpu_uuid=gpu_uuid,
        max_used_gib=limit,
        allowed_pids=allowed,
        strict=True,
    )


# ---------------------------------------------------------------------------
# Pluggable Stop-and-Swap Seam & Pause/Resume Hooks
# ---------------------------------------------------------------------------


@dataclass
class TrainerPauseState:
    """Bookkeeping returned by :func:`pause_trainer_for_rollout` for lossless resume."""

    device: Any
    model_moved_to_cpu: bool = False
    ref_moved_to_cpu: bool = False
    bnb_quant_states: list[tuple[Any, Any]] = field(default_factory=list)
    optimizer_tensors: list[tuple[dict[Any, Any], Any, Any]] = field(default_factory=list)
    resident_pause_state: dict[str, Any] | None = None
    layer_stream_paused: bool = False
    custom_state: Any = None
    vram_after_pause_gib: float | None = None


@runtime_checkable
class PauseHook(Protocol):
    """Optional custom pause callback (e.g. ``LayerStreamHandle.pause()``)."""

    def __call__(self, model: Any, optimizer: Any) -> Any: ...


@runtime_checkable
class ResumeHook(Protocol):
    """Optional custom resume callback (e.g. ``LayerStreamHandle.resume()``)."""

    def __call__(self, model: Any, optimizer: Any, custom_state: Any) -> None: ...


@dataclass
class SequentialRolloutRequest:
    """One prompt group requested from a :class:`RolloutBackend`."""

    prompt_index: int
    prompt_text: str
    prompt_token_ids: list[int]
    raw_prompt: Any
    row: dict[str, Any]
    num_generations: int
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repetition_penalty: float
    stop: tuple[str, ...] = ()


@dataclass
class SequentialRolloutResult:
    """Rollout completions + mandatory ``sampling_per_token_logps`` for one prompt group."""

    prompt_index: int
    prompt_token_ids: list[int]
    generations: list[Any]
    raw_prompt: Any
    row: dict[str, Any]


@runtime_checkable
class RolloutBackend(Protocol):
    """Pluggable stop-and-swap rollout backend (vLLM or external ``llama-server --lora``)."""

    def start(
        self,
        *,
        policy_path: Path | None,
        is_lora: bool,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> None: ...

    def generate_batch(
        self,
        requests: Sequence[SequentialRolloutRequest],
    ) -> list[SequentialRolloutResult]: ...

    def stop(self) -> dict[str, Any]: ...


def _has_bnb_quant_state(model: Any) -> bool:
    return any(getattr(param, "quant_state", None) is not None for param in model.parameters())


def _move_bnb_aware(model: Any, target: Any) -> list[tuple[Any, Any]]:
    """Move a model that may contain bitsandbytes ``Params4bit`` tensors without re-quantizing."""
    import torch

    moved_qstates: list[tuple[Any, Any]] = []
    target_dev = torch.device(target)
    for param in model.parameters():
        qs = getattr(param, "quant_state", None)
        if qs is not None:
            orig_dev = param.device
            param.data = param.data.to(target_dev, non_blocking=False)
            if hasattr(qs, "to"):
                qs.to(target_dev)
            moved_qstates.append((param, orig_dev))
        elif param.device != target_dev:
            param.data = param.data.to(target_dev, non_blocking=False)
    for buf in model.buffers():
        if buf.device != target_dev:
            buf.data = buf.data.to(target_dev, non_blocking=False)
    return moved_qstates


def _unwrap_model_candidates(model: Any) -> list[Any]:
    candidates = [model]
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                candidates.append(base)
    return candidates


def _get_layer_stream_handle(model: Any) -> Any:
    """Resolve an active ``LayerStreamHandle`` from ``model`` or its wrapped base model."""
    for candidate in _unwrap_model_candidates(model):
        handle = getattr(candidate, "_actuator_layer_stream_handle", None) or getattr(
            candidate, "_actuator_layer_stream", None
        )
        if handle is not None and callable(getattr(handle, "pause", None)):
            return handle
    return None


def _resolve_model_exec_device(model: Any) -> Any:
    """Resolve execution device preferring ``_actuator_execution_device`` on offloaded models."""
    import torch

    for candidate in _unwrap_model_candidates(model):
        exec_dev = getattr(candidate, "_actuator_execution_device", None)
        if exec_dev is not None:
            return torch.device(exec_dev)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )


def _has_prevent_device_move(model: Any) -> bool:
    return any(
        bool(getattr(c, "_actuator_prevent_device_move", False))
        for c in _unwrap_model_candidates(model)
    )


def _offload_optimizer_tensors(
    optimizer: Any,
    state: TrainerPauseState,
    rollback: list[tuple[dict[Any, Any], Any, Any, Any]],
) -> None:
    import torch

    if optimizer is None:
        return
    raw_opt = getattr(optimizer, "optimizer", optimizer)
    opt_state = getattr(raw_opt, "state", None)
    if not isinstance(opt_state, dict):
        opt_state = getattr(optimizer, "state", None)
    if not isinstance(opt_state, dict):
        return
    for param_state in opt_state.values():
        if not isinstance(param_state, dict):
            continue
        for key in list(param_state.keys()):
            val = param_state.get(key)
            if isinstance(val, torch.Tensor) and val.is_cuda:
                orig_dev = val.device
                cpu_copy = val.detach().to("cpu", non_blocking=False)
                param_state[key] = cpu_copy
                del val
                rollback.append((param_state, key, cpu_copy, orig_dev))
                state.optimizer_tensors.append((param_state, key, orig_dev))
            else:
                del val


def _rollback_pause_state(
    model: Any,
    ref_model: Any,
    state: TrainerPauseState,
    layer_stream: Any,
    rollback: list[tuple[dict[Any, Any], Any, Any, Any]],
) -> None:
    for param_state, key, cpu_copy, orig_dev in reversed(rollback):
        with contextlib.suppress(Exception):
            param_state[key] = cpu_copy.to(orig_dev, non_blocking=False)
    rollback.clear()
    if state.ref_moved_to_cpu and ref_model is not None and ref_model is not model:
        with contextlib.suppress(Exception):
            ref_model.to(state.device)
    if state.resident_pause_state is not None:
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath.layer_stream import restore_resident_gpu_state

            restore_resident_gpu_state(state.resident_pause_state)
    if state.model_moved_to_cpu:
        with contextlib.suppress(Exception):
            if state.bnb_quant_states:
                _move_bnb_aware(model, state.device)
            else:
                model.to(state.device)
    if (
        state.layer_stream_paused
        and layer_stream is not None
        and callable(getattr(layer_stream, "resume", None))
    ):
        with contextlib.suppress(Exception):
            layer_stream.resume()


def pause_trainer_for_rollout(
    model: Any,
    optimizer: Any = None,
    *,
    ref_model: Any = None,
    device: Any = None,
    pause_hook: PauseHook | None = None,
    gpu_index: int = 0,
    gpu_uuid: str | None = None,
) -> TrainerPauseState:
    """Offload policy weights, optional reference model, and optimizer states off GPU to CPU."""
    import torch

    if device is None:
        device = _resolve_model_exec_device(model)
    if optimizer is not None and callable(getattr(optimizer, "zero_grad", None)):
        optimizer.zero_grad(set_to_none=True)

    layer_stream: Any = None
    layer_stream_handled = False
    state = TrainerPauseState(device=device)
    rollback: list[tuple[dict[Any, Any], Any, Any, Any]] = []

    try:
        if pause_hook is not None:
            state.custom_state = pause_hook(model, optimizer)
        else:
            layer_stream = _get_layer_stream_handle(model)
            if layer_stream is not None and callable(getattr(layer_stream, "pause", None)):
                custom_state = layer_stream.pause()
                state.custom_state = custom_state
                layer_stream_handled = bool(
                    getattr(layer_stream, "active", True)
                    or (isinstance(custom_state, Mapping) and custom_state.get("paused"))
                )
                state.layer_stream_paused = layer_stream_handled

        if (
            pause_hook is None
            and not layer_stream_handled
            and getattr(device, "type", str(device)) != "cpu"
        ):
            if _has_prevent_device_move(model):
                from actuator.adapters.trl.fastpath.layer_stream import offload_resident_gpu_state

                state.resident_pause_state = offload_resident_gpu_state(model)
            else:
                if _has_bnb_quant_state(model):
                    state.bnb_quant_states = _move_bnb_aware(model, "cpu")
                else:
                    model.to("cpu")
                state.model_moved_to_cpu = True

        if (
            ref_model is not None
            and ref_model is not model
            and isinstance(ref_model, torch.nn.Module)
            and not _has_prevent_device_move(ref_model)
        ):
            ref_model.to("cpu")
            state.ref_moved_to_cpu = True

        _offload_optimizer_tensors(optimizer, state, rollback)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

        used_gib, _ = query_gpu_used_gib(gpu_index, gpu_uuid=gpu_uuid)
        state.vram_after_pause_gib = round(used_gib, 3) if used_gib is not None else None
        rollback.clear()
        return state
    except BaseException:
        _rollback_pause_state(model, ref_model, state, layer_stream, rollback)
        raise


def resume_trainer_after_rollout(
    model: Any,
    optimizer: Any,
    pause_state: TrainerPauseState,
    *,
    ref_model: Any = None,
    resume_hook: ResumeHook | None = None,
) -> None:
    """Restore policy weights, optional reference model, and optimizer states back onto GPU."""
    import torch

    if pause_state.model_moved_to_cpu:
        if pause_state.bnb_quant_states:
            _move_bnb_aware(model, pause_state.device)
        else:
            model.to(pause_state.device)
    if pause_state.resident_pause_state is not None:
        from actuator.adapters.trl.fastpath.layer_stream import restore_resident_gpu_state

        restore_resident_gpu_state(pause_state.resident_pause_state)
    if pause_state.ref_moved_to_cpu and ref_model is not None and ref_model is not model:
        ref_model.to(pause_state.device)
    if resume_hook is not None:
        resume_hook(model, optimizer, pause_state.custom_state)
    else:
        layer_stream = _get_layer_stream_handle(model)
        if layer_stream is not None and callable(getattr(layer_stream, "resume", None)):
            layer_stream.resume()
    for param_state, key, orig_dev in pause_state.optimizer_tensors:
        val = param_state.get(key)
        if isinstance(val, torch.Tensor):
            param_state[key] = val.to(orig_dev, non_blocking=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Atomic Round State Persistence & Model Metadata Helpers
# ---------------------------------------------------------------------------


def save_sequential_state(checkpoint_dir: Path, state: Mapping[str, Any]) -> Path:
    """Atomically write ``sequential_state.json`` inside ``checkpoint_dir``."""
    target = Path(checkpoint_dir) / SEQUENTIAL_STATE_FILENAME
    atomic_write_json(target, dict(state), indent=2, sort_keys=True)
    return target


def load_sequential_state(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """Read ``sequential_state.json`` from ``checkpoint_dir`` (or its parent if present)."""
    ckpt = Path(checkpoint_dir)
    for candidate in (ckpt / SEQUENTIAL_STATE_FILENAME, ckpt.parent / SEQUENTIAL_STATE_FILENAME):
        if candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return None


def _extract_reference_answer(row: Mapping[str, Any]) -> str | None:
    for key in ("answer", "solution", "ground_truth", "reference", "expected", "target"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _judge_max_model_len(model_id: str, requested: int) -> int:
    try:
        from actuator.recipes import memory

        cfg = memory.read_config(model_id, read_hub=False)
        for key in ("max_position_embeddings", "n_positions", "seq_length", "model_max_length"):
            val = cfg.get(key)
            if isinstance(val, int) and val > 0:
                return min(int(requested), int(val))
        text_cfg = cfg.get("text_config")
        if isinstance(text_cfg, Mapping):
            val = text_cfg.get("max_position_embeddings")
            if isinstance(val, int) and val > 0:
                return min(int(requested), int(val))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logger.debug("Could not read max_position_embeddings for %s: %s", model_id, exc)
    return int(requested)
