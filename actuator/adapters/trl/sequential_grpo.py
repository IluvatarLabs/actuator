"""Single-GPU stop-and-swap sequential GRPO trainer (``training.vllm_mode: sequential``).

Implements time-sliced 1-GPU GRPO with a pluggable :class:`RolloutBackend` interface and
reusable :func:`pause_trainer_for_rollout` / :func:`resume_trainer_after_rollout` hooks so
other stop-and-swap backends (such as ``llama-server --lora --cpu-moe`` with
``LayerStreamHandle.pause()/resume()``) reuse the exact same round loop, off-policy IS math,
sequential non-same-family judge step, and atomic round checkpointing without duplication.

Module-level imports stay strictly stdlib-only (zero top-level ``torch``, ``transformers``,
``trl``, ``peft``, or ``vllm`` imports) so Actuator's zero-torch boundaries stay intact.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace as dataclass_replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

__all__ = [
    "LlamaServerRolloutBackend",
    "ManagedLocalVLLMServer",
    "ManagedVLLMRolloutBackend",
    "PauseHook",
    "ResumeHook",
    "RolloutBackend",
    "SEQUENTIAL_STATE_FILENAME",
    "SequentialGRPOConfig",
    "SequentialJudgeResult",
    "SequentialJudgeRunner",
    "SequentialRolloutRequest",
    "SequentialRolloutResult",
    "TrainerPauseState",
    "get_sequential_grpo_trainer_class",
    "load_sequential_state",
    "pause_trainer_for_rollout",
    "query_gpu_compute_pids",
    "query_gpu_used_gib",
    "resolve_physical_gpu_identity",
    "resume_trainer_after_rollout",
    "save_sequential_state",
    "verify_gpu_vram_clear",
]

SEQUENTIAL_STATE_FILENAME = "sequential_state.json"

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SCORE_RE = re.compile(
    r"SCORE\s*[:=]\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*/\s*10(?:\.0+)?)?",
    re.IGNORECASE,
)
_BARE_SCORE_LINE_RE = re.compile(
    r"^\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*/\s*10(?:\.0+)?)?\s*$"
)
_VERDICT_RE = re.compile(r"VERDICT\s*[:=]\s*(CORRECT|INCORRECT|YES|NO|PASS|FAIL)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Physical GPU Identity, VRAM & Process Leak Verification (Pure Stdlib)
# ---------------------------------------------------------------------------


def _normalize_uuid(raw: str | None) -> str | None:
    if not raw:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if not text.startswith("gpu-"):
        text = f"gpu-{text}"
    return text


def _nvml_cuda_uuid(raw: str | None) -> str | None:
    """Return NVML/CUDA-compatible uppercase ``GPU-<uuid>`` string, or ``None``."""
    norm = _normalize_uuid(raw)
    if norm is None:
        return None
    return "GPU-" + norm[4:]


def resolve_physical_gpu_identity(logical_device: int = 0) -> tuple[int, str | None]:
    """Resolve ``(physical_index, normalized_uuid)`` for ``logical_device`` across
    ``CUDA_VISIBLE_DEVICES`` remappings."""
    gpu_uuid: str | None = None
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(logical_device)
                raw_uuid = getattr(props, "uuid", None)
                if raw_uuid is not None:
                    gpu_uuid = _normalize_uuid(str(raw_uuid))
        except Exception:  # noqa: BLE001
            gpu_uuid = None

    if gpu_uuid is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid",
                    "--format=csv,noheader",
                ],
                stderr=subprocess.PIPE,
                text=True,
                timeout=10.0,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and _normalize_uuid(parts[1]) == gpu_uuid and parts[0].isdigit():
                    return int(parts[0]), gpu_uuid
        except Exception:  # noqa: BLE001
            pass

    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_vis:
        tokens = [tok.strip() for tok in raw_vis.split(",") if tok.strip()]
        if 0 <= logical_device < len(tokens):
            tok = tokens[logical_device]
            if tok.isdigit():
                return int(tok), gpu_uuid
            if tok.lower().startswith("gpu-"):
                return int(logical_device), _normalize_uuid(tok)
    return int(logical_device), gpu_uuid


def query_gpu_used_gib(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> tuple[float | None, str]:
    """Return ``(used_gib, source)`` for the target physical GPU safely across NVML quirks."""
    target_uuid = _normalize_uuid(gpu_uuid)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            row_idx = int(parts[0]) if parts[0].isdigit() else None
            row_uuid = _normalize_uuid(parts[1])
            matched = (
                (target_uuid is not None and row_uuid == target_uuid)
                or (target_uuid is None and row_idx == int(gpu_index))
            )
            if matched:
                return float(parts[2]) / 1024.0, "nvidia-smi"
    except Exception:  # noqa: BLE001
        pass

    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(torch.cuda.current_device())
                return (total_b - free_b) / float(1024**3), "torch_cuda_mem_get_info"
        except Exception:  # noqa: BLE001
            pass
    return None, "unavailable"


def _query_gpu_compute_pids_with_status(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> tuple[list[int] | None, str]:
    """Return ``(pids, source)`` via ``nvidia-smi``; ``pids`` is ``None`` when unavailable."""
    target_uuid = _normalize_uuid(gpu_uuid)
    if target_uuid is None:
        _, target_uuid = resolve_physical_gpu_identity(gpu_index)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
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
            if len(parts) != 2 or not parts[0]:
                return None, "malformed"
            row_uuid = _normalize_uuid(parts[0])
            if row_uuid is None:
                return None, "malformed"
            if not parts[1].isdigit():
                return None, "malformed"
            if target_uuid is None or row_uuid == target_uuid:
                pids.append(int(parts[1]))
        return pids, "nvidia-smi"
    except FileNotFoundError:
        return None, "not_found"
    except Exception:  # noqa: BLE001
        return None, "unavailable"


def query_gpu_compute_pids(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> list[int] | None:
    """Return active CUDA compute PIDs on the target GPU via ``nvidia-smi``, or ``None`` if telemetry is unavailable."""
    pids, _ = _query_gpu_compute_pids_with_status(gpu_index, gpu_uuid=gpu_uuid)
    return pids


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
    """Wait until no external GPU processes remain and VRAM drops below ``max_used_gib``.

    Never treats unavailable NVML/``nvidia-smi`` telemetry as clear/empty. Fails loudly with
    :class:`RuntimeError` (when ``strict=True``) or returns ``cleared=False, verified=False``
    (when ``strict=False``) if telemetry is unavailable or orphaned GPU processes/VRAM persist.
    """
    allowed = {int(pid) for pid in allowed_pids}
    deadline = time.monotonic() + float(timeout_s)
    last_used: float | None = None
    last_src = "unavailable"
    last_pids_src = "unavailable"
    last_extra_pids: list[int] | None = None

    while True:
        used_gib, src = query_gpu_used_gib(gpu_index, gpu_uuid=gpu_uuid)
        pids, pids_src = _query_gpu_compute_pids_with_status(gpu_index, gpu_uuid=gpu_uuid)
        extra_pids = None if pids is None else [pid for pid in pids if pid not in allowed]
        last_used, last_src, last_pids_src, last_extra_pids = used_gib, src, pids_src, extra_pids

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
                    f"(vram_source={last_src}, compute_pids_source={last_pids_src}, "
                    f"used_gib={last_used}). Refusing to continue without verified GPU release."
                )
            return {
                "gpu_index": int(gpu_index),
                "used_gib": round(last_used, 3) if last_used is not None else None,
                "source": last_src,
                "leaked_pids": last_extra_pids,
                "cleared": False,
                "verified": False,
            }

        if time.monotonic() >= deadline:
            used_desc = f"{last_used:.3f} GiB" if last_used is not None else "unavailable"
            if strict:
                raise RuntimeError(
                    f"GPU {gpu_index} failed clean teardown within {timeout_s:.1f}s "
                    f"(used={used_desc} vs limit {max_used_gib:.2f} GiB via {last_src}; "
                    f"compute_pids_source={last_pids_src}; leaked_pids={last_extra_pids}). "
                    "Refusing to continue with leaked or unverified GPU state."
                )
            return {
                "gpu_index": int(gpu_index),
                "used_gib": round(last_used, 3) if last_used is not None else None,
                "source": last_src,
                "leaked_pids": last_extra_pids,
                "cleared": False,
                "verified": False,
            }
        time.sleep(float(poll_interval_s))


def _pick_ephemeral_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pluggable Stop-and-Swap Seam (Reusable Across Rollout Backends)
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
    generations: list[Any]  # Sequence of GenerationOutput with exact token_ids + logprobs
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
    for param in model.parameters():
        if getattr(param, "quant_state", None) is not None:
            return True
    return False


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


def _get_layer_stream_handle(model: Any) -> Any:
    """Resolve an active ``LayerStreamHandle`` from ``model`` or its wrapped base model."""
    for candidate in (model,):
        handle = getattr(candidate, "_actuator_layer_stream_handle", None)
        if handle is None:
            handle = getattr(candidate, "_actuator_layer_stream", None)
        if handle is not None and callable(getattr(handle, "pause", None)):
            return handle
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                handle = getattr(base, "_actuator_layer_stream_handle", None)
                if handle is None:
                    handle = getattr(base, "_actuator_layer_stream", None)
                if handle is not None and callable(getattr(handle, "pause", None)):
                    return handle
    return None


def _resolve_model_exec_device(model: Any) -> Any:
    """Resolve execution device preferring ``_actuator_execution_device`` on offloaded models."""
    import torch

    for candidate in (model,):
        exec_dev = getattr(candidate, "_actuator_execution_device", None)
        if exec_dev is not None:
            return torch.device(exec_dev)
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None:
                exec_dev = getattr(base, "_actuator_execution_device", None)
                if exec_dev is not None:
                    return torch.device(exec_dev)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )


def _has_prevent_device_move(model: Any) -> bool:
    if bool(getattr(model, "_actuator_prevent_device_move", False)):
        return True
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                return bool(getattr(base, "_actuator_prevent_device_move", False))
    return False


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
    """Offload policy weights, optional reference model, and optimizer states off GPU to CPU.

    Preserves ``nn.Parameter`` and ``optimizer.state[param]`` object identities so resuming
    restores exact Adam/ActGRA moments without rebuilding the optimizer. Delegates weight
    streaming + resident offload to ``LayerStreamHandle.pause()`` when present (including
    resident-only handles when all layers fit under ``offload_layers: auto``), safely offloads
    ``_actuator_prevent_device_move`` models via :func:`offload_resident_gpu_state`, and rolls
    back partial model/optimizer moves atomically on any ``BaseException``.
    """
    import torch

    if device is None:
        device = _resolve_model_exec_device(model)

    if optimizer is not None and callable(getattr(optimizer, "zero_grad", None)):
        optimizer.zero_grad(set_to_none=True)

    custom_state: Any = None
    layer_stream: Any = None
    layer_stream_handled = False
    state = TrainerPauseState(device=device)
    # Record ONLY CPU-backed rollback tuples (param_state, key, cpu_copy, orig_dev) so
    # ZERO original CUDA tensors stay referenced across empty_cache() and VRAM telemetry.
    opt_rollback_records: list[tuple[dict[Any, Any], Any, Any, Any]] = []

    try:
        if pause_hook is not None:
            custom_state = pause_hook(model, optimizer)
            state.custom_state = custom_state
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

        prevent_move = _has_prevent_device_move(model)
        if (
            pause_hook is None
            and not layer_stream_handled
            and getattr(device, "type", str(device)) != "cpu"
        ):
            if prevent_move:
                from actuator.adapters.trl.fastpath.layer_stream import (
                    offload_resident_gpu_state,
                )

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

        if optimizer is not None:
            raw_opt = getattr(optimizer, "optimizer", optimizer)
            opt_state = getattr(raw_opt, "state", None)
            if not isinstance(opt_state, dict):
                opt_state = getattr(optimizer, "state", None)
            if isinstance(opt_state, dict):
                for param_state in opt_state.values():
                    if not isinstance(param_state, dict):
                        continue
                    for key in list(param_state.keys()):
                        val = param_state.get(key)
                        # Only offload CUDA state tensors; skip 0-D CPU step tensors cleanly.
                        if isinstance(val, torch.Tensor) and val.is_cuda:
                            orig_dev = val.device
                            cpu_copy = val.detach().to("cpu", non_blocking=False)
                            param_state[key] = cpu_copy
                            del val
                            opt_rollback_records.append((param_state, key, cpu_copy, orig_dev))
                            state.optimizer_tensors.append((param_state, key, orig_dev))
                        else:
                            del val

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

        used_gib, _ = query_gpu_used_gib(gpu_index, gpu_uuid=gpu_uuid)
        state.vram_after_pause_gib = round(used_gib, 3) if used_gib is not None else None
        opt_rollback_records.clear()
        return state
    except BaseException:
        for param_state, key, cpu_copy, orig_dev in reversed(opt_rollback_records):
            with contextlib.suppress(Exception):
                param_state[key] = cpu_copy.to(orig_dev, non_blocking=False)
        opt_rollback_records.clear()
        if state.ref_moved_to_cpu and ref_model is not None and ref_model is not model:
            with contextlib.suppress(Exception):
                ref_model.to(state.device)
        if state.resident_pause_state is not None:
            with contextlib.suppress(Exception):
                from actuator.adapters.trl.fastpath.layer_stream import (
                    restore_resident_gpu_state,
                )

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
# Managed Single-GPU vLLM Server & Rollout Backend (PIECEWISE CUDA Graphs)
# ---------------------------------------------------------------------------


_MIN_SAFE_VLLM_UTIL = 0.05
_MIN_SAFE_VLLM_BYTES = int(0.5 * (1024**3))


def _query_gpu_mem_bytes_nvidia_smi(
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for the target GPU via pure-stdlib ``nvidia-smi``."""
    target_uuid = _normalize_uuid(gpu_uuid)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            row_idx = int(parts[0]) if parts[0].isdigit() else None
            row_uuid = _normalize_uuid(parts[1])
            matched = (
                (target_uuid is not None and row_uuid == target_uuid)
                or (target_uuid is None and row_idx == int(gpu_index))
            )
            if matched:
                free_b = int(float(parts[2]) * (1024**2))
                total_b = int(float(parts[3]) * (1024**2))
                if total_b > 0:
                    return free_b, total_b
    except Exception:  # noqa: BLE001
        pass
    return None


def _clamp_vllm_gpu_utilization(
    requested_util: float,
    *,
    vram_limit_gb: float | None = None,
    gpu_index: int = 0,
    gpu_uuid: str | None = None,
    gpu_memory_info: tuple[int, int] | None = None,
) -> float:
    """Clamp ``--gpu-memory-utilization`` strictly below live free memory and hard VRAM caps.

    Always resolves effective ``vram_limit_gb`` via :func:`actuator.recipes.hardware.vram_limit_gib`
    (capturing ``ACTUATOR_VRAM_LIMIT_GB``), enforces ``min(requested_util, computed_cap)`` even when
    ``computed_cap <= 0.10``, and raises :class:`ActuatorRefusal` loudly when remaining VRAM
    headroom is insufficient to boot vLLM safely.
    """
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.hardware import vram_limit_gib

    effective_limit = vram_limit_gib(vram_limit_gb)
    req_raw = float(requested_util)
    if not math.isfinite(req_raw) or req_raw <= 0.0:
        raise ActuatorRefusal(
            f"Invalid vllm_gpu_memory_utilization={requested_util!r}; must be a finite number in (0, 0.95].",
            code="incompatible",
            facts={"requested_util": requested_util},
        )
    req = min(0.95, req_raw)

    mem_info = gpu_memory_info
    if mem_info is None and "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                mem_info = torch.cuda.mem_get_info(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            mem_info = None
    if mem_info is None:
        mem_info = _query_gpu_mem_bytes_nvidia_smi(gpu_index=gpu_index, gpu_uuid=gpu_uuid)

    if mem_info is None:
        if effective_limit is not None:
            raise ActuatorRefusal(
                f"Cannot enforce vram_limit_gb={effective_limit} GiB for sequential vLLM because "
                "live GPU memory probes failed (both torch.cuda.mem_get_info and nvidia-smi were "
                f"unavailable). Refusing to fall back to uncapped vllm_gpu_memory_utilization={req:.4f}.",
                code="insufficient_memory",
                facts={"requested_util": req, "vram_limit_gb": effective_limit},
            )
        if req < _MIN_SAFE_VLLM_UTIL:
            raise ActuatorRefusal(
                f"Requested vllm_gpu_memory_utilization ({req:.4f}) is below safe minimum "
                f"{_MIN_SAFE_VLLM_UTIL:.2f} to boot sequential vLLM.",
                code="insufficient_memory",
                facts={"requested_util": req, "vram_limit_gb": effective_limit},
            )
        return round(req, 4)

    free_b, total_b = int(mem_info[0]), int(mem_info[1])
    if total_b <= 0:
        raise ActuatorRefusal(
            f"Reported total GPU memory is invalid ({total_b} bytes); cannot boot sequential vLLM.",
            code="insufficient_memory",
            facts={"free_bytes": free_b, "total_bytes": total_b},
        )
    used_b = max(0, total_b - free_b)
    free_margin_b = min(int(0.04 * total_b), int(1.0 * (1024**3)))
    usable_from_free_b = free_b - free_margin_b
    if effective_limit is not None:
        cap_b = int(float(effective_limit) * (1024**3))
        limit_margin_b = min(int(0.02 * total_b), int(0.5 * (1024**3)))
        usable_from_cap_b = cap_b - used_b - limit_margin_b
        usable_b = min(usable_from_free_b, usable_from_cap_b)
    else:
        usable_b = usable_from_free_b

    computed_cap = usable_b / float(total_b)
    if usable_b < _MIN_SAFE_VLLM_BYTES or computed_cap < _MIN_SAFE_VLLM_UTIL:
        raise ActuatorRefusal(
            "Insufficient GPU VRAM headroom to boot sequential vLLM safely "
            f"(free={free_b / float(1024**3):.2f} GiB, used={used_b / float(1024**3):.2f} GiB, "
            f"total={total_b / float(1024**3):.2f} GiB, vram_limit_gb={effective_limit}, "
            f"usable={max(0, usable_b) / float(1024**3):.2f} GiB, "
            f"computed_cap={max(0.0, computed_cap):.4f} < {_MIN_SAFE_VLLM_UTIL:.2f}). "
            "Increase --vram-limit-gb or free GPU memory before launching sequential vLLM.",
            code="insufficient_memory",
            facts={
                "free_gib": round(free_b / float(1024**3), 3),
                "used_gib": round(used_b / float(1024**3), 3),
                "total_gib": round(total_b / float(1024**3), 3),
                "vram_limit_gb": effective_limit,
                "computed_cap": round(max(0.0, computed_cap), 4),
            },
        )

    effective_util = min(req, computed_cap)
    if effective_util < _MIN_SAFE_VLLM_UTIL:
        raise ActuatorRefusal(
            f"Effective vllm_gpu_memory_utilization ({effective_util:.4f}) is below safe minimum "
            f"{_MIN_SAFE_VLLM_UTIL:.2f} to boot sequential vLLM.",
            code="insufficient_memory",
            facts={
                "requested_util": req,
                "computed_cap": round(computed_cap, 4),
                "vram_limit_gb": effective_limit,
            },
        )
    return round(effective_util, 4)


def _terminate_process_group(
    proc: subprocess.Popen[Any] | None,
    pgid: int | None,
    *,
    grace_s: float = 25.0,
    label: str = "Sequential rollout server",
) -> None:
    """Send SIGTERM then SIGKILL to an entire POSIX process group and verify zero survivors."""
    if pgid is None and proc is not None:
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid

    if pgid is not None and hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
    elif proc is not None and proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()

    grace_deadline = time.monotonic() + float(grace_s)
    while time.monotonic() < grace_deadline:
        leader_done = proc is None or proc.poll() is not None
        group_alive = pgid is not None and _pgid_alive(pgid)
        if leader_done and not group_alive:
            break
        time.sleep(0.2)

    leader_done = proc is None or proc.poll() is not None
    group_alive = pgid is not None and _pgid_alive(pgid)
    if not leader_done or group_alive:
        logger.warning(
            "%s process group %s did not exit within %.1fs; escalating to SIGKILL.",
            label,
            pgid,
            grace_s,
        )
        if pgid is not None and hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        kill_deadline = time.monotonic() + 15.0
        while time.monotonic() < kill_deadline:
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.25)
            leader_done = proc is None or proc.poll() is not None
            group_alive = pgid is not None and _pgid_alive(pgid)
            if leader_done and not group_alive:
                break
            time.sleep(0.2)

    if proc is not None and proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)

    if pgid is not None and _pgid_alive(pgid):
        raise RuntimeError(
            f"{label} process group {pgid} survived SIGKILL; refusing to continue "
            "with orphaned GPU child processes."
        )


def _pgid_alive(pgid: int) -> bool:
    """Return True if any process in POSIX process group ``pgid`` still exists."""
    if not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ManagedLocalVLLMServer:
    """Lifecycle manager for a loopback-only single-GPU vLLM subprocess with clean teardown."""

    def __init__(
        self,
        *,
        model: str,
        served_model_name: str,
        revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        port: int = 0,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        vram_limit_gb: float | None = None,
        max_num_seqs: int = 16,
        enable_lora: bool = False,
        max_lora_rank: int = 32,
        lora_dir: Path | None = None,
        lora_name: str = "active_lora",
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        logprobs_mode: str | None = "processed_logprobs",
        python_exe: str | None = None,
        log_path: Path | None = None,
        extra_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        from actuator.recipes.hardware import vram_limit_gib

        self.model = str(model)
        self.revision = str(revision).strip() if revision else None
        self.served_model_name = str(served_model_name)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.port = int(port) if int(port) > 0 else _pick_ephemeral_loopback_port()
        self.max_model_len = int(max_model_len)
        self.requested_gpu_memory_utilization = float(gpu_memory_utilization)
        self.effective_gpu_memory_utilization = self.requested_gpu_memory_utilization
        self.vram_limit_gb = vram_limit_gib(vram_limit_gb)
        self.max_num_seqs = int(max_num_seqs)
        self.enable_lora = bool(enable_lora)
        self.max_lora_rank = int(max_lora_rank)
        self.lora_dir = Path(lora_dir) if lora_dir is not None else None
        self.lora_name = str(lora_name)
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.logprobs_mode = str(logprobs_mode).strip() if logprobs_mode else None
        self.python_exe = str(python_exe or sys.executable)
        self.log_path = Path(log_path) if log_path is not None else Path("vllm_sequential.log")
        self.extra_args = tuple(str(a) for a in extra_args)
        self.extra_env = dict(extra_env or {})
        self.proc: subprocess.Popen[str] | None = None
        self._pgid: int | None = None
        self._spawned: bool = False
        self._ever_spawned: bool = False
        self._stop_result: dict[str, Any] | None = None
        self._log_fh: Any = None
        self._baseline_used_gib: float | None = None
        self._preexisting_gpu_pids: set[int] = set()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_command(self) -> list[str]:
        from actuator.recipes.schema import hub_source, vllm_lora_rank

        self.effective_gpu_memory_utilization = _clamp_vllm_gpu_utilization(
            self.requested_gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
        )
        model_arg = self.model
        rev_arg = self.revision
        if not Path(model_arg).expanduser().exists():
            parsed_repo, parsed_rev = hub_source(model_arg)
            model_arg = parsed_repo
            if rev_arg is None and parsed_rev is not None:
                rev_arg = parsed_rev
        cmd = [
            self.python_exe,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model_arg,
            "--served-model-name",
            self.served_model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--gpu-memory-utilization",
            str(self.effective_gpu_memory_utilization),
            "--max-model-len",
            str(self.max_model_len),
            "--max-num-seqs",
            str(self.max_num_seqs),
        ]
        extra_has_rev = any(a == "--revision" or a.startswith("--revision=") for a in self.extra_args)
        if rev_arg and not extra_has_rev:
            cmd.extend(["--revision", str(rev_arg)])
        extra_has_lpm = any(
            a == "--logprobs-mode" or a.startswith("--logprobs-mode=") for a in self.extra_args
        )
        if self.logprobs_mode and not extra_has_lpm:
            cmd.extend(["--logprobs-mode", self.logprobs_mode])
        if self.enforce_eager:
            cmd.append("--enforce-eager")
        elif self.cudagraph_mode:
            cmd.extend(
                [
                    "--compilation-config",
                    json.dumps({"cudagraph_mode": self.cudagraph_mode}),
                ]
            )
        if self.enable_lora:
            rank = vllm_lora_rank(self.max_lora_rank) or 32
            cmd.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    str(rank),
                    "--max-loras",
                    "2",
                ]
            )
            if self.lora_dir is not None and self.lora_dir.is_dir():
                cmd.extend(["--lora-modules", f"{self.lora_name}={self.lora_dir.resolve()}"])
        if self.trust_remote_code:
            cmd.append("--trust-remote-code")
        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd

    def _tail_log(self, lines: int = 40) -> str:
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return "<log unavailable>"

    def start(
        self,
        *,
        health_timeout_s: float = 600.0,
        baseline_used_gib: float | None = None,
    ) -> str:
        if baseline_used_gib is None:
            measured_gib, _ = query_gpu_used_gib(self.gpu_index, gpu_uuid=self.gpu_uuid)
            self._baseline_used_gib = measured_gib
        else:
            self._baseline_used_gib = baseline_used_gib
        pre_pids = query_gpu_compute_pids(self.gpu_index, gpu_uuid=self.gpu_uuid)
        self._preexisting_gpu_pids = set(pre_pids or ())
        self._spawned = False
        self._ever_spawned = False
        self._stop_result = None
        self._pgid = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command()
        env = dict(os.environ)
        if not env.get("CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        if not env.get("CUDA_HOME"):
            cuda_home = Path("/usr/local/cuda")
            if (cuda_home / "bin" / "nvcc").is_file():
                env["CUDA_HOME"] = str(cuda_home)
                env["PATH"] = f"{cuda_home / 'bin'}:{env.get('PATH', '')}"
        for key, val in self.extra_env.items():
            env[key] = val

        logger.info(
            "Starting sequential vLLM on GPU %d (port=%d, util=%.3f, cudagraph=%s, lora=%s)",
            self.gpu_index,
            self.port,
            self.effective_gpu_memory_utilization,
            "EAGER" if self.enforce_eager else self.cudagraph_mode,
            self.lora_dir,
        )
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )
            self._spawned = True
            self._ever_spawned = True
            try:
                self._pgid = os.getpgid(self.proc.pid)
            except OSError:
                self._pgid = self.proc.pid

            health_url = f"{self.base_url}/health"
            deadline = time.monotonic() + float(health_timeout_s)
            while time.monotonic() < deadline:
                rc = self.proc.poll()
                if rc is not None:
                    tail = self._tail_log(40)
                    raise RuntimeError(
                        f"Sequential vLLM exited prematurely with code {rc}. "
                        f"Log tail ({self.log_path}):\n{tail}"
                    )
                try:
                    req = urllib.request.Request(health_url, method="GET")
                    with _LOOPBACK_OPENER.open(req, timeout=5.0) as resp:
                        if resp.status == 200:
                            logger.info("Sequential vLLM healthy at %s", self.base_url)
                            if (
                                self.enable_lora
                                and self.lora_dir is not None
                                and self.lora_dir.is_dir()
                            ):
                                return self.lora_name
                            return self.served_model_name
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.5)

            tail = self._tail_log(40)
            raise TimeoutError(
                f"Sequential vLLM did not become healthy at {health_url} within "
                f"{health_timeout_s:.0f}s.\nLog tail ({self.log_path}):\n{tail}"
            )
        except BaseException:
            if self._spawned:
                self.stop(verify_vram=True)
            elif self._log_fh is not None:
                with contextlib.suppress(Exception):
                    self._log_fh.close()
                self._log_fh = None
            raise

    def stop(
        self,
        *,
        grace_s: float = 25.0,
        verify_vram: bool = True,
        allowed_pids: Collection[int] | None = None,
        vram_tolerance_gib: float = 1.5,
    ) -> dict[str, Any]:
        """Terminate the entire vLLM process group cleanly and verify zero leaked GPU PIDs / VRAM."""
        proc = self.proc
        pgid = self._pgid
        was_spawned = self._spawned
        self.proc = None
        self._pgid = None

        if not was_spawned and proc is None and pgid is None:
            if self._log_fh is not None:
                with contextlib.suppress(Exception):
                    self._log_fh.close()
                self._log_fh = None
            if not self._ever_spawned:
                return {
                    "gpu_index": self.gpu_index,
                    "leaked_pids": [],
                    "cleared": True,
                    "verified": True,
                    "spawned": False,
                }
            if self._stop_result is not None:
                return dict(self._stop_result)
            return {
                "gpu_index": self.gpu_index,
                "leaked_pids": None,
                "cleared": False,
                "verified": False,
            }

        _terminate_process_group(proc, pgid, grace_s=grace_s, label="Sequential vLLM")

        if self._log_fh is not None:
            with contextlib.suppress(Exception):
                self._log_fh.close()
            self._log_fh = None

        self._spawned = False
        self._stop_result = {
            "gpu_index": self.gpu_index,
            "leaked_pids": None,
            "cleared": False,
            "verified": False,
        }
        if verify_vram:
            allowed = (
                (set(self._preexisting_gpu_pids) | {os.getpid()})
                if allowed_pids is None
                else set(allowed_pids)
            )
            base = float(self._baseline_used_gib or 0.0)
            limit = max(2.0, base + float(vram_tolerance_gib))
            result = verify_gpu_vram_clear(
                self.gpu_index,
                gpu_uuid=self.gpu_uuid,
                max_used_gib=limit,
                allowed_pids=allowed,
                strict=True,
            )
            self._stop_result = result
            return result
        return dict(self._stop_result)


def _parse_logprob_token_id_list(
    raw_tokens: Sequence[Any], *, field_name: str
) -> list[int]:
    """Strictly validate ``token_id:<int>`` entries in a vLLM logprobs token list.

    If ANY element starts with ``"token_id:"``, EVERY element MUST be a well-formed
    ``"token_id:<non-negative int>"`` string; any mixed or malformed entry raises loudly.
    """
    has_tid_prefix = any(
        isinstance(tok, str) and tok.startswith("token_id:") for tok in raw_tokens
    )
    if not has_tid_prefix:
        return []
    parsed: list[int] = []
    for idx, tok in enumerate(raw_tokens):
        if not isinstance(tok, str) or not tok.startswith("token_id:"):
            raise RuntimeError(
                f"Sequential vLLM returned mixed/non-token_id entry in logprobs.{field_name} "
                f"at index {idx}: {tok!r}; refusing misaligned rollout."
            )
        tail = tok.removeprefix("token_id:")
        if not (tail.isascii() and tail.isdigit()):
            raise RuntimeError(
                f"Sequential vLLM returned malformed token_id entry in logprobs.{field_name} "
                f"at index {idx}: {tok!r}; refusing misaligned rollout."
            )
        parsed.append(int(tail))
    return parsed


def _validate_raw_vllm_choice(choice: Mapping[str, Any]) -> tuple[list[int], list[float]]:
    """Strictly validate raw vLLM choice ``token_ids`` and finite ``logprobs`` BEFORE parsing.

    Refuses text re-encoding, length mismatches, padding, truncation, or ``None``/non-finite
    logprobs so off-policy importance sampling never trains on fabricated logprobs.
    """
    lp_block = choice.get("logprobs")
    token_ids_raw = choice.get("token_ids")

    lp_token_ids: list[int] = []
    lp_tokens_count: int | None = None
    raw_lps_seq: list[Any] | None = None
    if isinstance(lp_block, Mapping):
        if isinstance(lp_block.get("token_logprobs"), list):
            raw_lps_seq = list(lp_block["token_logprobs"])
            raw_toks = lp_block.get("tokens")
            if isinstance(raw_toks, list):
                lp_tokens_count = len(raw_toks)
                lp_token_ids = _parse_logprob_token_id_list(raw_toks, field_name="tokens")
        elif isinstance(lp_block.get("content"), list):
            content_list = lp_block["content"]
            raw_lps_seq = [
                entry.get("logprob") if isinstance(entry, Mapping) else None
                for entry in content_list
            ]
            raw_content_toks = [
                entry.get("token") if isinstance(entry, Mapping) else None
                for entry in content_list
            ]
            lp_tokens_count = len(raw_content_toks)
            lp_token_ids = _parse_logprob_token_id_list(raw_content_toks, field_name="content")

    raw_ids: list[int] | None = None
    if isinstance(token_ids_raw, list):
        validated_ids: list[int] = []
        for idx, tid in enumerate(token_ids_raw):
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise RuntimeError(
                    f"Sequential vLLM returned non-integer token_id at index {idx}: {tid!r}."
                )
            validated_ids.append(int(tid))
        raw_ids = validated_ids
        if lp_token_ids and lp_token_ids != raw_ids:
            raise RuntimeError(
                "Sequential vLLM token_ids disagree with logprobs token_id entries "
                f"(len {len(raw_ids)} vs {len(lp_token_ids)}); refusing misaligned rollout."
            )
        if lp_tokens_count is not None and lp_tokens_count != len(raw_ids):
            raise RuntimeError(
                f"Sequential vLLM returned {lp_tokens_count} logprobs tokens for "
                f"{len(raw_ids)} token_ids; refusing misaligned rollout."
            )
    elif lp_token_ids:
        raw_ids = lp_token_ids
    else:
        text_val = str(choice.get("text") or "")
        if not text_val and isinstance(choice.get("message"), Mapping):
            text_val = str(choice["message"].get("content") or "")
        if text_val:
            raise RuntimeError(
                "Sequential vLLM omitted exact token_ids for a non-empty completion; refusing "
                "to re-encode completion text for off-policy importance sampling."
            )
        raw_ids = []

    if not raw_ids:
        if raw_lps_seq:
            raise RuntimeError(
                f"Sequential vLLM returned {len(raw_lps_seq)} logprobs for an empty token_ids "
                "completion; refusing misaligned rollout."
            )
        return [], []

    if raw_lps_seq is None:
        raise RuntimeError(
            "Sequential vLLM omitted logprobs for a non-empty completion; refusing to train "
            "without sampling_per_token_logps."
        )
    if len(raw_lps_seq) != len(raw_ids):
        raise RuntimeError(
            f"Sequential vLLM returned {len(raw_lps_seq)} logprobs for {len(raw_ids)} token_ids; "
            "refusing to pad or truncate sampling_per_token_logps."
        )

    validated_lps: list[float] = []
    for idx, lp_val in enumerate(raw_lps_seq):
        if lp_val is None or isinstance(lp_val, bool) or not isinstance(lp_val, (int, float)):
            raise RuntimeError(
                f"Sequential vLLM returned missing/non-numeric logprob at token {idx}: {lp_val!r}; "
                "refusing to substitute 0.0 for sampling_per_token_logps."
            )
        flp = float(lp_val)
        if not math.isfinite(flp):
            raise RuntimeError(
                f"Sequential vLLM returned non-finite logprob at token {idx}: {lp_val!r}; "
                "refusing to train on corrupt sampling_per_token_logps."
            )
        validated_lps.append(flp)

    return raw_ids, validated_lps


class ManagedVLLMRolloutBackend:
    """Default :class:`RolloutBackend` spawning a fresh single-GPU vLLM server per round."""

    def __init__(
        self,
        *,
        base_model: str,
        tokenizer: Any,
        work_dir: Path,
        base_revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        vram_limit_gb: float | None = None,
        max_num_seqs: int = 16,
        max_lora_rank: int = 32,
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        request_timeout_s: float = 180.0,
        concurrency: int = 8,
        health_timeout_s: float = 600.0,
    ) -> None:
        self.base_model = str(base_model)
        self.base_revision = base_revision
        self.tokenizer = tokenizer
        self.work_dir = Path(work_dir)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.vram_limit_gb = vram_limit_gb
        self.max_num_seqs = int(max_num_seqs)
        self.max_lora_rank = int(max_lora_rank)
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.request_timeout_s = float(request_timeout_s)
        self.concurrency = max(1, int(concurrency))
        self.health_timeout_s = float(health_timeout_s)

        self._server: ManagedLocalVLLMServer | None = None
        self._served_model: str | None = None

    def start(
        self,
        *,
        policy_path: Path | None,
        is_lora: bool,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> None:
        log_path = self.work_dir / f"round_{round_idx:04d}_policy_vllm.log"
        use_local_weights = policy_path is not None and not is_lora
        model_arg = str(policy_path) if use_local_weights else self.base_model
        rev_arg = None if use_local_weights else self.base_revision
        lora_dir = policy_path if (policy_path is not None and is_lora) else None
        server = ManagedLocalVLLMServer(
            model=model_arg,
            revision=rev_arg,
            served_model_name="actuator_seq_policy",
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            max_num_seqs=self.max_num_seqs,
            enable_lora=bool(is_lora and lora_dir is not None),
            max_lora_rank=self.max_lora_rank,
            lora_dir=lora_dir,
            lora_name=f"policy_r{round_idx:04d}",
            cudagraph_mode=self.cudagraph_mode,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
            logprobs_mode="processed_logprobs",
            log_path=log_path,
        )
        self._server = server
        self._served_model = server.start(
            health_timeout_s=self.health_timeout_s,
            baseline_used_gib=baseline_used_gib,
        )

    def _generate_one(self, req: SequentialRolloutRequest) -> SequentialRolloutResult:
        from actuator.adapters.trl.async_grpo import _parse_vllm_choice

        if self._server is None or self._served_model is None:
            raise RuntimeError("ManagedVLLMRolloutBackend.start() must be called before generate_batch().")
        payload: dict[str, Any] = {
            "model": self._served_model,
            "prompt": list(req.prompt_token_ids),
            "n": int(req.num_generations),
            "max_tokens": int(req.max_tokens),
            "temperature": float(req.temperature),
            "top_p": float(req.top_p),
            "repetition_penalty": float(req.repetition_penalty),
            "logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if req.top_k is not None and int(req.top_k) != 0:
            payload["top_k"] = int(req.top_k)
        if req.min_p and float(req.min_p) > 0.0:
            payload["min_p"] = float(req.min_p)
        if req.stop:
            payload["stop"] = list(req.stop)

        url = f"{self._server.base_url}/v1/completions"
        http_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOOPBACK_OPENER.open(http_req, timeout=self.request_timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices") or []
        if len(choices) != int(req.num_generations):
            raise RuntimeError(
                f"Sequential vLLM returned {len(choices)} choices for prompt {req.prompt_index}, "
                f"expected {req.num_generations}."
            )
        generations = []
        for choice in choices:
            raw_ids, raw_lps = _validate_raw_vllm_choice(choice)
            gen = _parse_vllm_choice(choice, req.prompt_token_ids, tokenizer=self.tokenizer)
            if gen.token_ids != raw_ids or len(gen.logprobs) != len(raw_lps):
                raise RuntimeError(
                    "Sequential vLLM choice parser altered validated token/logprob counts "
                    f"(raw={len(raw_ids)}, parsed_ids={len(gen.token_ids)}, "
                    f"parsed_lps={len(gen.logprobs)})."
                )
            gen.token_ids = list(raw_ids)
            gen.logprobs = list(raw_lps)
            generations.append(gen)
        return SequentialRolloutResult(
            prompt_index=req.prompt_index,
            prompt_token_ids=list(req.prompt_token_ids),
            generations=generations,
            raw_prompt=req.raw_prompt,
            row=dict(req.row),
        )

    def generate_batch(
        self,
        requests: Sequence[SequentialRolloutRequest],
    ) -> list[SequentialRolloutResult]:
        if not requests:
            return []
        workers = min(self.concurrency, len(requests))
        if workers <= 1:
            return [self._generate_one(req) for req in requests]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._generate_one, req) for req in requests]
            return [fut.result() for fut in futures]

    def stop(self) -> dict[str, Any]:
        server = self._server
        self._server = None
        self._served_model = None
        if server is None:
            return {
                "gpu_index": self.gpu_index,
                "leaked_pids": [],
                "cleared": True,
                "verified": True,
                "spawned": False,
            }
        return server.stop(verify_vram=True)


# ---------------------------------------------------------------------------
# Streamed Packed-GGUF Stop-and-Swap Rollout Backend (llama-server --lora)
# ---------------------------------------------------------------------------


def _query_pid_gpu_used_gib(
    pid: int,
    gpu_index: int = 0,
    *,
    gpu_uuid: str | None = None,
) -> float | None:
    """Best-effort NVML / ``nvidia-smi`` VRAM used by a single process on ``gpu_index`` (GiB)."""
    target_pid = int(pid)
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            nvml_uuid = _nvml_cuda_uuid(gpu_uuid)
            handle = (
                pynvml.nvmlDeviceGetHandleByUUID(nvml_uuid.encode("utf-8"))
                if nvml_uuid
                else pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))
            )
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            total_b = sum(
                int(p.usedGpuMemory or 0) for p in procs if int(p.pid) == target_pid
            )
            if total_b > 0:
                return total_b / float(1024**3)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        pass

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
                try:
                    total_mib += float(parts[2])
                except ValueError:
                    pass
        if total_mib > 0.0:
            return total_mib / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return None


class LlamaServerRolloutBackend:
    """Stop-and-swap :class:`RolloutBackend` launching Actuator's pinned ``llama-server``
    with ``--model <base.gguf> --lora <step_adapter.gguf>`` and VRAM-budgeted
    ``--cpu-moe`` / ``--n-cpu-moe`` / ``-ngl`` offload flags.

    Plugs directly into :class:`SequentialGRPOTrainer` (zero duplicate stop-and-swap loop),
    exporting each round's PEFT adapter via :func:`actuator.compress.lora_gguf.export_peft_to_lora_gguf`,
    collecting exact post-sampling temperature-only log-probabilities
    (``return_tokens=true, n_probs=1, post_sampling_probs=true, samplers=["temperature"]``),
    and enforcing the same ``-pgid`` teardown + :func:`verify_gpu_vram_clear` gate.
    """

    def __init__(
        self,
        *,
        base_gguf: str | Path,
        tokenizer: Any,
        work_dir: Path,
        gguf_manifest: Any = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        max_model_len: int = 4096,
        vram_limit_gb: float | None = None,
        cpu_moe: int | bool | None = None,
        kv_quant: str | None = None,
        lora_dtype: str = "f16",
        tools_dir: Path | None = None,
        request_timeout_s: float = 600.0,
        health_timeout_s: float = 900.0,
        seed: int = 42,
        extra_args: Sequence[str] = (),
    ) -> None:
        from actuator.recipes.hardware import vram_limit_gib

        # Preserve logical snapshot symlink filenames (never .resolve() into hash blobs).
        self.base_gguf = Path(os.path.abspath(os.path.expanduser(str(base_gguf))))
        self.tokenizer = tokenizer
        self.work_dir = Path(work_dir)
        self.gguf_manifest = gguf_manifest
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.max_model_len = max(512, int(max_model_len))
        self.vram_limit_gb = vram_limit_gib(vram_limit_gb)
        self.cpu_moe = cpu_moe
        self.kv_quant = kv_quant
        self.lora_dtype = str(lora_dtype or "f16").strip().lower()
        self.tools_dir = Path(tools_dir).expanduser().absolute() if tools_dir is not None else None
        self.request_timeout_s = float(request_timeout_s)
        self.health_timeout_s = float(health_timeout_s)
        self.seed = int(seed)
        self.extra_args = tuple(str(a) for a in extra_args)

        self.proc: subprocess.Popen[str] | None = None
        self._pgid: int | None = None
        self._port: int | None = None
        self._log_path: Path | None = None
        self._log_fh: Any = None
        self._spawned: bool = False
        self._ever_spawned: bool = False
        self._stop_result: dict[str, Any] | None = None
        self._baseline_used_gib: float | None = None
        self._preexisting_gpu_pids: set[int] = set()
        self._round_idx: int = 0
        self._transient_lora_gguf: Path | None = None
        self._last_offload_plan: dict[str, Any] | None = None
        self.last_round_stats: dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        if self._port is None:
            raise RuntimeError("LlamaServerRolloutBackend is not running.")
        return f"http://127.0.0.1:{self._port}"

    def _tail_log(self, lines: int = 40) -> str:
        if self._log_path is None:
            return "<log unavailable>"
        try:
            content = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return "<log unavailable>"

    def _verified_base_gguf(self) -> Path:
        """Verify complete logical GGUF shard set and normalize ``self.base_gguf`` to shard 1."""
        from actuator.eval.quantized import resolve_complete_gguf_shards

        manifest_paths = getattr(self.gguf_manifest, "base_gguf_paths", ()) or ()
        shards = resolve_complete_gguf_shards(
            self.base_gguf, manifest_paths=manifest_paths, check_header=True
        )
        self.base_gguf = shards[0]
        return shards[0]

    def _resolve_lora_gguf(
        self, policy_path: Path | None, *, is_lora: bool, round_idx: int
    ) -> Path | None:
        if policy_path is None or not is_lora:
            return None
        p = Path(os.path.abspath(os.path.expanduser(str(policy_path))))
        if p.is_file() and p.suffix.lower() == ".gguf":
            return p
        if p.is_dir():
            from actuator.compress.lora_gguf import export_peft_to_lora_gguf

            verified_base = self._verified_base_gguf()
            self.work_dir.mkdir(parents=True, exist_ok=True)
            out_gguf = self.work_dir / f"round_{round_idx:04d}_rollout_adapter.gguf"
            export_peft_to_lora_gguf(
                p,
                out_gguf,
                manifest=self.gguf_manifest,
                base_gguf=verified_base,
                lora_dtype=self.lora_dtype,
            )
            self._transient_lora_gguf = out_gguf
            return out_gguf
        raise FileNotFoundError(
            f"LlamaServerRolloutBackend expected a PEFT directory or .gguf LoRA file, got {p}."
        )

    def start(
        self,
        *,
        policy_path: Path | None,
        is_lora: bool,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> None:
        from actuator.eval.quantized import (
            build_llama_server_rollout_cmd,
            plan_llama_server_offload,
            resolve_llama_server_bin,
        )

        self._round_idx = int(round_idx)
        self._transient_lora_gguf = None
        self.last_round_stats = {}
        if baseline_used_gib is None:
            measured_gib, _ = query_gpu_used_gib(self.gpu_index, gpu_uuid=self.gpu_uuid)
            self._baseline_used_gib = measured_gib
        else:
            self._baseline_used_gib = baseline_used_gib
        pre_pids = query_gpu_compute_pids(self.gpu_index, gpu_uuid=self.gpu_uuid)
        self._preexisting_gpu_pids = set(pre_pids or ())
        self._spawned = False
        self._ever_spawned = False
        self._stop_result = None
        self._pgid = None

        verified_base = self._verified_base_gguf()
        server_bin = resolve_llama_server_bin(tools_dir=self.tools_dir)
        lora_gguf = self._resolve_lora_gguf(policy_path, is_lora=is_lora, round_idx=round_idx)
        mem_info = _query_gpu_mem_bytes_nvidia_smi(gpu_index=self.gpu_index, gpu_uuid=self.gpu_uuid)
        gpu_free_b = mem_info[0] if mem_info is not None else None
        # For vram_limit_gb budgeting, subtract the paused trainer process's own VRAM rather
        # than unrelated desktop compositors (physical gpu_free_bytes still prevents real OOM).
        trainer_pid_gib = _query_pid_gpu_used_gib(
            os.getpid(), self.gpu_index, gpu_uuid=self.gpu_uuid
        )
        plan_baseline_gib = (
            trainer_pid_gib if trainer_pid_gib is not None else self._baseline_used_gib
        )
        manifest_paths = getattr(self.gguf_manifest, "base_gguf_paths", ()) or ()
        offload_plan = plan_llama_server_offload(
            verified_base,
            vram_limit_gb=self.vram_limit_gb,
            baseline_used_gib=plan_baseline_gib,
            context=self.max_model_len,
            parallel=1,
            gpu_free_bytes=gpu_free_b,
            cpu_moe=self.cpu_moe,
            kv_quant=self.kv_quant,
            manifest_paths=manifest_paths,
            server_bin=server_bin,
        )
        self._last_offload_plan = offload_plan

        self._port = _pick_ephemeral_loopback_port()
        cmd = build_llama_server_rollout_cmd(
            server_bin,
            verified_base,
            port=self._port,
            context=self.max_model_len,
            parallel=1,
            lora_gguf=lora_gguf,
            kv_quant=self.kv_quant,
            offload_flags=offload_plan["flags"],
            threads=offload_plan.get("cpu_threads"),
            extra_args=self.extra_args,
        )

        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self.work_dir / f"round_{round_idx:04d}_llama_server.log"
        env = dict(os.environ)
        # Always pin llama-server strictly to the single accounted GPU (never inherit
        # multi-GPU CUDA_VISIBLE_DEVICES="0,1" from parent).
        env["CUDA_VISIBLE_DEVICES"] = _nvml_cuda_uuid(self.gpu_uuid) or str(int(self.gpu_index))

        logger.info(
            "Starting sequential llama-server on GPU %d (port=%d, model=%s, lora=%s, offload=%s)",
            self.gpu_index,
            self._port,
            self.base_gguf.name,
            lora_gguf.name if lora_gguf is not None else None,
            " ".join(offload_plan["flags"]),
        )
        t_boot = time.perf_counter()
        self._log_fh = self._log_path.open("w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                cwd=str(server_bin.parent),
                start_new_session=True,
            )
            self._spawned = True
            self._ever_spawned = True
            try:
                self._pgid = os.getpgid(self.proc.pid)
            except OSError:
                self._pgid = self.proc.pid

            health_url = f"{self.base_url}/health"
            deadline = time.monotonic() + float(self.health_timeout_s)
            while time.monotonic() < deadline:
                rc = self.proc.poll()
                if rc is not None:
                    tail = self._tail_log(40)
                    raise RuntimeError(
                        f"Sequential llama-server exited prematurely with code {rc}. "
                        f"Log tail ({self._log_path}):\n{tail}"
                    )
                try:
                    req = urllib.request.Request(health_url, method="GET")
                    with _LOOPBACK_OPENER.open(req, timeout=5.0) as resp:
                        if resp.status == 200:
                            boot_s = time.perf_counter() - t_boot
                            logger.info(
                                "Sequential llama-server healthy at %s in %.1fs",
                                self.base_url,
                                boot_s,
                            )
                            self.last_round_stats = {
                                "backend": "llama_server",
                                "startup_s": round(boot_s, 2),
                                "offload_plan": dict(offload_plan),
                                "lora_gguf": str(lora_gguf) if lora_gguf is not None else None,
                                "predicted_tokens": 0,
                                "predicted_ms": 0.0,
                                "decode_tok_s": None,
                            }
                            return
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)

            tail = self._tail_log(40)
            raise TimeoutError(
                f"Sequential llama-server did not become healthy at {health_url} within "
                f"{self.health_timeout_s:.0f}s.\nLog tail ({self._log_path}):\n{tail}"
            )
        except BaseException:
            if self._spawned:
                self.stop()
            elif self._log_fh is not None:
                with contextlib.suppress(Exception):
                    self._log_fh.close()
                self._log_fh = None
            raise

    def _generate_one_completion(
        self, req: SequentialRolloutRequest, *, gen_idx: int
    ) -> tuple[Any, int, float]:
        from actuator.adapters.trl.async_grpo import GenerationOutput
        from actuator.eval.quantized import parse_llama_server_completion_logprobs

        if self.proc is None or self._port is None:
            raise RuntimeError(
                "LlamaServerRolloutBackend.start() must be called before generate_batch()."
            )
        gen_seed = (
            self.seed + self._round_idx * 100003 + req.prompt_index * 1009 + gen_idx * 17
        ) & 0x7FFFFFFF
        # Strictly temperature-only sampling so post_sampling_probs matches the trainer's
        # log_softmax(logits / temperature) with zero top_k/top_p/min_p support truncation.
        payload: dict[str, Any] = {
            "prompt": list(req.prompt_token_ids),
            "n_predict": int(req.max_tokens),
            "temperature": float(req.temperature),
            "samplers": ["temperature"],
            "repeat_penalty": 1.0,
            "return_tokens": True,
            "n_probs": 1,
            "post_sampling_probs": True,
            "cache_prompt": False,
            "seed": gen_seed,
        }
        if req.stop:
            payload["stop"] = list(req.stop)

        url = f"{self.base_url}/completion"
        http_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with _LOOPBACK_OPENER.open(http_req, timeout=self.request_timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0

        token_ids, logprobs, text, finish_reason = parse_llama_server_completion_logprobs(body)
        if not text and token_ids and self.tokenizer is not None:
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)

        timings = body.get("timings")
        pred_n = len(token_ids)
        pred_ms = wall_ms
        if isinstance(timings, Mapping):
            raw_pn = timings.get("predicted_n")
            raw_pms = timings.get("predicted_ms")
            if isinstance(raw_pn, (int, float)) and raw_pn > 0:
                pred_n = int(raw_pn)
            if isinstance(raw_pms, (int, float)) and raw_pms > 0.0:
                pred_ms = float(raw_pms)

        gen = GenerationOutput(
            prompt_token_ids=list(req.prompt_token_ids),
            token_ids=token_ids,
            logprobs=logprobs,
            text=text,
            finish_reason=finish_reason,
        )
        return gen, pred_n, pred_ms

    def generate_eval_completion(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
        stop: Sequence[str] = (),
    ) -> tuple[list[int], str, bool]:
        """Run one evaluation completion against the running ``llama-server`` instance.

        Used by paired held-out and probe-pack evaluations on streamed packed-GGUF GRPO runs
        so evaluation never falls back to naive streamed Hugging Face ``generate()``.
        Returns ``(token_ids, text, eos_stopped)``.
        """
        if self.proc is None or self._port is None:
            raise RuntimeError(
                "LlamaServerRolloutBackend.start() must be called before generate_eval_completion()."
            )
        if int(max_tokens) <= 0:
            return [], "", False
        payload: dict[str, Any] = {
            "prompt": [int(t) for t in prompt_token_ids],
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "samplers": ["temperature"],
            "repeat_penalty": 1.0,
            "return_tokens": True,
            "cache_prompt": False,
        }
        if seed is not None:
            payload["seed"] = int(seed) & 0x7FFFFFFF
        if stop:
            payload["stop"] = [str(s) for s in stop]

        url = f"{self.base_url}/completion"
        http_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOOPBACK_OPENER.open(http_req, timeout=self.request_timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        raw_tokens = body.get("tokens")
        if not isinstance(raw_tokens, list):
            raise RuntimeError(
                "llama-server /completion eval response omitted 'tokens'."
            )
        token_ids: list[int] = []
        for idx, tid in enumerate(raw_tokens):
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise RuntimeError(
                    f"llama-server eval returned non-integer token ID at index {idx}: {tid!r}."
                )
            token_ids.append(int(tid))

        text = str(body.get("content") or "")
        if not text and token_ids and self.tokenizer is not None:
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        stop_raw = str(body.get("stop_type") or "").strip().lower()
        eos_stopped = stop_raw in ("eos", "word")
        return token_ids, text, eos_stopped

    def generate_batch(
        self,
        requests: Sequence[SequentialRolloutRequest],
    ) -> list[SequentialRolloutResult]:
        if not requests:
            return []
        results: list[SequentialRolloutResult] = []
        total_pred_n = 0
        total_pred_ms = 0.0
        for req in requests:
            generations = []
            for gen_idx in range(int(req.num_generations)):
                gen, pred_n, pred_ms = self._generate_one_completion(req, gen_idx=gen_idx)
                generations.append(gen)
                total_pred_n += pred_n
                total_pred_ms += pred_ms
            results.append(
                SequentialRolloutResult(
                    prompt_index=req.prompt_index,
                    prompt_token_ids=list(req.prompt_token_ids),
                    generations=generations,
                    raw_prompt=req.raw_prompt,
                    row=dict(req.row),
                )
            )
        self.last_round_stats["predicted_tokens"] = int(total_pred_n)
        self.last_round_stats["predicted_ms"] = round(total_pred_ms, 2)
        self.last_round_stats["decode_tok_s"] = (
            round(total_pred_n / (total_pred_ms / 1000.0), 3)
            if total_pred_n > 0 and total_pred_ms > 0.0
            else None
        )
        return results

    def stop(
        self,
        *,
        grace_s: float = 25.0,
        verify_vram: bool = True,
        allowed_pids: Collection[int] | None = None,
        vram_tolerance_gib: float = 1.5,
    ) -> dict[str, Any]:
        """Terminate the ``llama-server`` process group cleanly and verify zero leaked GPU PIDs / VRAM."""
        proc = self.proc
        pgid = self._pgid
        was_spawned = self._spawned
        self.proc = None
        self._pgid = None
        self._port = None

        transient = self._transient_lora_gguf
        self._transient_lora_gguf = None
        if transient is not None:
            with contextlib.suppress(OSError):
                transient.unlink()

        if not was_spawned and proc is None and pgid is None:
            if self._log_fh is not None:
                with contextlib.suppress(Exception):
                    self._log_fh.close()
                self._log_fh = None
            if not self._ever_spawned:
                return {
                    "gpu_index": self.gpu_index,
                    "leaked_pids": [],
                    "cleared": True,
                    "verified": True,
                    "spawned": False,
                }
            if self._stop_result is not None:
                return dict(self._stop_result)
            return {
                "gpu_index": self.gpu_index,
                "leaked_pids": None,
                "cleared": False,
                "verified": False,
            }

        _terminate_process_group(proc, pgid, grace_s=grace_s, label="Sequential llama-server")

        if self._log_fh is not None:
            with contextlib.suppress(Exception):
                self._log_fh.close()
            self._log_fh = None

        self._spawned = False
        self._stop_result = {
            "gpu_index": self.gpu_index,
            "leaked_pids": None,
            "cleared": False,
            "verified": False,
        }
        if verify_vram:
            allowed = (
                (set(self._preexisting_gpu_pids) | {os.getpid()})
                if allowed_pids is None
                else set(allowed_pids)
            )
            base = float(self._baseline_used_gib or 0.0)
            limit = max(2.0, base + float(vram_tolerance_gib))
            result = verify_gpu_vram_clear(
                self.gpu_index,
                gpu_uuid=self.gpu_uuid,
                max_used_gib=limit,
                allowed_pids=allowed,
                strict=True,
            )
            self._stop_result = result
            return result
        return dict(self._stop_result)


# ---------------------------------------------------------------------------
# Optional Sequential Non-Same-Family Judge Phase
# ---------------------------------------------------------------------------


@dataclass
class SequentialJudgeResult:
    """Scores and telemetry produced by :class:`SequentialJudgeRunner`."""

    judge_model: str
    scores: list[list[float | None]]
    graded_count: int
    parse_failures: int
    mean_score: float | None
    vram_after_stop: dict[str, Any]


def _extract_reference_answer(row: Mapping[str, Any]) -> str | None:
    for key in ("answer", "solution", "ground_truth", "reference", "expected", "target"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _parse_judge_score(text: str) -> float | None:
    """Parse a judge score on ONE unified 0-10 scale and normalize to ``[0.0, 1.0]``.

    - Parses the final ``SCORE: <x>`` (optional ``/10``) strictly within ``[0, 10]`` and ALWAYS
      divides by ``10.0`` (``SCORE: 1 -> 0.1``, ``SCORE: 2 -> 0.2``, ``SCORE: 10 -> 1.0``).
    - Rejects out-of-range scores (returns ``None``).
    - Falls back to the final ``VERDICT: CORRECT|INCORRECT|YES|NO|PASS|FAIL`` (``1.0`` / ``0.0``),
      or a bare numeric final line in ``[0, 10]`` divided by ``10.0``.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    score_matches = _SCORE_RE.findall(cleaned)
    if score_matches:
        val = float(score_matches[-1])
        if not math.isfinite(val) or val < 0.0 or val > 10.0:
            return None
        return val / 10.0
    verdict_matches = _VERDICT_RE.findall(cleaned)
    if verdict_matches:
        tok = verdict_matches[-1].upper()
        return 1.0 if tok in ("CORRECT", "YES", "PASS") else 0.0
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if non_empty_lines:
        m_bare = _BARE_SCORE_LINE_RE.match(non_empty_lines[-1])
        if m_bare:
            val = float(m_bare.group(1))
            if not math.isfinite(val) or val < 0.0 or val > 10.0:
                return None
            return val / 10.0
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
    except Exception:  # noqa: BLE001
        pass
    return int(requested)


class SequentialJudgeRunner:
    """Serves a non-same-family judge model sequentially on the same GPU, grades rollouts,
    and guarantees clean teardown with zero leaked GPU processes/VRAM."""

    def __init__(
        self,
        *,
        judge_model: str,
        policy_model: str,
        work_dir: Path,
        judge_model_id: str | None = None,
        policy_model_id: str | None = None,
        revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        gpu_memory_utilization: float = 0.80,
        vram_limit_gb: float | None = None,
        max_model_len: int = 4096,
        max_tokens: int = 256,
        reasoning_effort: str | None = None,
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        concurrency: int = 8,
        timeout_s: float = 120.0,
    ) -> None:
        from actuator.eval.providers import validate_judge_against_policy

        judge_candidates = tuple(
            dict.fromkeys(
                s for s in (str(judge_model_id or "").strip(), str(judge_model or "").strip()) if s
            )
        )
        policy_candidates = tuple(
            dict.fromkeys(
                s for s in (str(policy_model_id or "").strip(), str(policy_model or "").strip()) if s
            )
        )
        # Validate every raw/snapshot pair via canonicalized family matching so local HF cache
        # snapshot hashes (models--Org--Model/snapshots/<40-hex>) never bypass same-family refusal.
        for j_cand in judge_candidates:
            for p_cand in policy_candidates:
                validate_judge_against_policy(
                    j_cand,
                    p_cand,
                    allow_smaller_judge=True,
                    context="training.sequential_judge_model",
                )

        self.judge_model = str(judge_model)
        self.judge_model_id = str(judge_model_id or judge_model)
        self.policy_model = str(policy_model)
        self.policy_model_id = str(policy_model_id or policy_model)
        self.revision = str(revision).strip() if revision else None
        self.work_dir = Path(work_dir)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.vram_limit_gb = vram_limit_gb
        self.max_model_len = _judge_max_model_len(self.judge_model, max_model_len)
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.concurrency = max(1, int(concurrency))
        self.timeout_s = float(timeout_s)
        self._last_teardown_verified: bool = False

    def _grade_single(
        self,
        base_url: str,
        served_model: str,
        *,
        prompt_text: str,
        completion_text: str,
        reference: str | None,
    ) -> float | None:
        if reference is not None:
            user_content = (
                "Grade whether the candidate response correctly answers the user prompt "
                "relative to the reference answer on a 0 to 10 scale "
                "(0 = completely wrong, 10 = completely correct).\n\n"
                f"Prompt:\n{prompt_text[:1200]}\n\n"
                f"Reference Answer:\n{reference[:600]}\n\n"
                f"Candidate Response:\n{completion_text[:1200]}\n\n"
                "Respond with final lines in the exact format:\n"
                "VERDICT: CORRECT\nSCORE: <number between 0 and 10>\n"
                "or\n"
                "VERDICT: INCORRECT\nSCORE: <number between 0 and 10>"
            )
        else:
            user_content = (
                "Rate the quality and correctness of the candidate response to the prompt "
                "on a 0 to 10 scale (0 = completely wrong, 10 = completely correct).\n\n"
                f"Prompt:\n{prompt_text[:1200]}\n\n"
                f"Candidate Response:\n{completion_text[:1200]}\n\n"
                "Respond with a final line in the exact format:\n"
                "SCORE: <number between 0 and 10>"
            )

        payload: dict[str, Any] = {
            "model": served_model,
            "messages": [
                {"role": "system", "content": "You are a concise, impartial grading judge."},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort

        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOOPBACK_OPENER.open(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        text = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        return _parse_judge_score(text)

    def grade_round(
        self,
        rollouts: Sequence[SequentialRolloutResult],
        *,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> SequentialJudgeResult:
        self._last_teardown_verified = False
        log_path = self.work_dir / f"round_{round_idx:04d}_judge_vllm.log"
        server = ManagedLocalVLLMServer(
            model=self.judge_model,
            revision=self.revision,
            served_model_name="actuator_seq_judge",
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            max_num_seqs=max(4, self.concurrency),
            enable_lora=False,
            cudagraph_mode=self.cudagraph_mode,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
            logprobs_mode=None,
            log_path=log_path,
        )
        tasks: list[tuple[int, int, str, str, str | None]] = []
        for g_idx, res in enumerate(rollouts):
            ref = _extract_reference_answer(res.row)
            prompt_text = (
                res.raw_prompt
                if isinstance(res.raw_prompt, str)
                else "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}"
                    for m in (res.raw_prompt or ())
                    if isinstance(m, Mapping)
                )
            )
            for s_idx, gen in enumerate(res.generations):
                tasks.append((g_idx, s_idx, prompt_text, gen.text, ref))

        scores: list[list[float | None]] = [
            [None] * len(res.generations) for res in rollouts
        ]
        graded_count = 0
        parse_failures = 0
        vram_after_stop: dict[str, Any] = {}

        try:
            served_model = server.start(baseline_used_gib=baseline_used_gib)
            workers = min(self.concurrency, max(1, len(tasks)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(
                        self._grade_single,
                        server.base_url,
                        served_model,
                        prompt_text=p_txt,
                        completion_text=c_txt,
                        reference=ref,
                    ): (g_idx, s_idx)
                    for g_idx, s_idx, p_txt, c_txt, ref in tasks
                }
                for fut, (g_idx, s_idx) in fut_map.items():
                    val = fut.result()
                    scores[g_idx][s_idx] = val
                    if val is None:
                        parse_failures += 1
                    else:
                        graded_count += 1
        finally:
            vram_after_stop = server.stop(verify_vram=True)
            self._last_teardown_verified = _teardown_is_verified_clear(vram_after_stop)

        if not self._last_teardown_verified:
            raise RuntimeError(
                f"Sequential judge teardown did not verify clean GPU release: {vram_after_stop!r}."
            )

        valid_vals = [v for row in scores for v in row if v is not None]
        mean_score = (sum(valid_vals) / len(valid_vals)) if valid_vals else None
        return SequentialJudgeResult(
            judge_model=self.judge_model_id,
            scores=scores,
            graded_count=graded_count,
            parse_failures=parse_failures,
            mean_score=mean_score,
            vram_after_stop=vram_after_stop,
        )


# ---------------------------------------------------------------------------
# Atomic Round State Persistence (Resume + --stop-after-round)
# ---------------------------------------------------------------------------


def save_sequential_state(checkpoint_dir: Path, state: Mapping[str, Any]) -> Path:
    """Atomically write ``sequential_state.json`` inside ``checkpoint_dir``."""
    target = Path(checkpoint_dir) / SEQUENTIAL_STATE_FILENAME
    _write_json_atomic(target, state)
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


# ---------------------------------------------------------------------------
# Sequential GRPO Configuration & Trainer
# ---------------------------------------------------------------------------


@dataclass
class SequentialGRPOConfig:
    """Configuration for :class:`SequentialGRPOTrainer`."""

    base_model: str
    base_revision: str | None = None
    policy_model_id: str = ""
    stop_after_round: int | None = None
    sequential_judge_model: str | None = None
    sequential_judge_model_id: str | None = None
    sequential_judge_revision: str | None = None
    sequential_judge_reasoning_effort: str | None = None
    sequential_judge_max_tokens: int = 256
    vllm_gpu_memory_utilization: float = 0.85
    vllm_max_model_len: int | None = None
    max_length: int | None = None
    vllm_max_num_seqs: int = 16
    cudagraph_mode: str = "PIECEWISE"
    enforce_eager: bool = False
    lora_r: int | None = None
    trust_remote_code: bool = False
    enable_thinking: bool | None = None
    vram_limit_gb: float | None = None
    loss_type: str = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    ipo_eps: float = 0.2
    max_importance_ratio: float = 10.0
    seq_veto_threshold: float | None = 1e-4
    microbatch_tokens: int | None = None
    rollout_concurrency: int = 8
    health_timeout_s: float = 600.0
    rollout_backend_kind: str = "vllm"


def _resolve_awaitable(value: Any) -> Any:
    """Run an awaitable reward result synchronously, safely handling running event loops."""
    if not inspect.isawaitable(value):
        return value
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


def _call_reward_func(
    fn: Callable[..., Any],
    *,
    prompts: list[Any],
    completions: list[Any],
    completion_ids: list[list[int]],
    rows: Sequence[Mapping[str, Any]],
    finish_reasons: Sequence[str] = (),
    truncated: Sequence[bool] = (),
    group_ids: Sequence[Any] | None = None,
    answer_judge: Any = None,
    trainer_state: Any = None,
) -> list[float | None]:
    """Invoke a sync or async TRL-compatible reward callable safely.

    - Runtime metadata (``group_ids``, ``finish_reasons``, ``finish_reason``, ``truncated``,
      ``answer_judge``, ``trainer_state``) strictly takes precedence over dataset columns and
      cannot be injected via dataset fields.
    - Awaits coroutine/awaitable returns before validation.
    - Preserves ``None`` and non-finite (``NaN``/``Inf``) rewards as ``None`` (never ``0.0``).
    """
    runtime_finish = (
        list(finish_reasons) if len(finish_reasons) == len(completions) else [""] * len(completions)
    )
    runtime_trunc = (
        list(truncated) if len(truncated) == len(completions) else [False] * len(completions)
    )
    reserved_runtime = frozenset(
        {
            "prompt",
            "prompts",
            "completion",
            "completions",
            "completion_ids",
            "group_id",
            "group_ids",
            "finish_reasons",
            "finish_reason",
            "truncated",
            "answer_judge",
            "trainer_state",
        }
    )
    extra_cols: dict[str, list[Any]] = {}
    if rows:
        all_keys: set[str] = set()
        for row in rows:
            all_keys.update(row.keys())
        for key in sorted(all_keys):
            if key in reserved_runtime:
                continue
            extra_cols[key] = [row.get(key) for row in rows]

    kwargs: dict[str, Any] = {
        **extra_cols,
        "prompts": prompts,
        "completions": completions,
        "completion_ids": completion_ids,
        "finish_reasons": runtime_finish,
        "finish_reason": runtime_finish,
        "truncated": runtime_trunc,
    }
    if answer_judge is not None:
        kwargs["answer_judge"] = answer_judge
    if group_ids is not None:
        g_list = list(group_ids)
    else:
        g_list = list(range(len(completions)))
    kwargs["group_ids"] = g_list
    kwargs["group_id"] = g_list
    if trainer_state is not None:
        kwargs["trainer_state"] = trainer_state
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    except (TypeError, ValueError):
        pass

    raw = _resolve_awaitable(fn(**kwargs))
    raw_list = list(raw)
    if len(raw_list) != len(completions):
        raise RuntimeError(
            f"Reward callable {getattr(fn, '__name__', repr(fn))} returned {len(raw_list)} "
            f"values for {len(completions)} completions."
        )
    out: list[float | None] = []
    for val in raw_list:
        if val is None or isinstance(val, bool):
            out.append(None)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            out.append(None)
            continue
        if not math.isfinite(fval):
            out.append(None)
        else:
            out.append(fval)
    return out


def _compute_sequential_advantages(
    groups: Sequence[Sequence[Any]],
    *,
    scale_rewards: str = "group",
    eps: float = 1e-6,
) -> list[list[float]]:
    """Compute advantages for grouped trajectories supporting ``"group"``, ``"batch"``, and ``"none"``.

    Unscored trajectories (``ok=False`` or non-finite ``reward``) are excluded from BOTH group
    baselines and group/batch standard deviations and receive ``0.0`` advantage.
    """
    mode = str(scale_rewards or "group").strip().lower()
    if mode not in ("group", "batch", "none"):
        raise ValueError(f"Unsupported scale_rewards={scale_rewards!r}; expected 'group', 'batch', or 'none'.")

    def _is_valid(traj: Any) -> bool:
        if not bool(getattr(traj, "ok", True)):
            return False
        rew = getattr(traj, "reward", float("nan"))
        return isinstance(rew, (int, float)) and not isinstance(rew, bool) and math.isfinite(float(rew))

    batch_std = 1.0
    if mode == "batch":
        all_valid_rewards = [float(t.reward) for g in groups for t in g if _is_valid(t)]
        if len(all_valid_rewards) > 1:
            b_mean = sum(all_valid_rewards) / len(all_valid_rewards)
            b_var = sum((r - b_mean) ** 2 for r in all_valid_rewards) / len(all_valid_rewards)
            batch_std = math.sqrt(max(0.0, b_var))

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
            g_var = sum((r - g_mean) ** 2 for r in valid_rewards) / len(valid_rewards)
            denom_std = math.sqrt(max(0.0, g_var))
        elif mode == "batch":
            denom_std = batch_std
        else:
            denom_std = 1.0

        g_out: list[float] = []
        for t in group:
            if not _is_valid(t):
                adv = 0.0
            else:
                diff = float(t.reward) - g_mean
                if mode == "none":
                    adv = diff
                else:
                    adv = 0.0 if denom_std < eps else diff / (denom_std + eps)
            t.advantage = float(adv)
            g_out.append(float(adv))
        results.append(g_out)
    return results


def _validate_sequential_lora_for_vllm(model: Any, *, fallback_rank: int | None = None) -> int:
    """Validate a PEFT LoRA adapter for vLLM serving and return max effective LoRA rank.

    Checks TRL's ``validate_lora_for_vllm_sync`` (when available) AND explicitly verifies
    DoRA, biases, ``modules_to_save``, ``trainable_token_indices``, ``rank_pattern`` max rank,
    and vLLM's maximum supported LoRA rank (<= 512) BEFORE launching vLLM.
    """
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.schema import vllm_lora_rank

    peft_cfgs = getattr(model, "peft_config", None)
    if not isinstance(peft_cfgs, Mapping) or not peft_cfgs:
        return int(fallback_rank or 32)

    try:
        from trl.trainer.async_grpo_trainer import validate_lora_for_vllm_sync
    except ImportError:
        validate_lora_for_vllm_sync = None

    cfg: Any = None
    if validate_lora_for_vllm_sync is not None:
        try:
            cfg = validate_lora_for_vllm_sync(model)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Sequential vLLM cannot serve this LoRA adapter: {exc}. "
                "Use standard plain LoRA (no DoRA, bias='none', no modules_to_save, rank <= 512).",
                code="compat_conflict",
            ) from exc

    if cfg is None:
        active_adapters = getattr(model, "active_adapters", None)
        if isinstance(active_adapters, Sequence) and not isinstance(active_adapters, str) and active_adapters:
            active_name = str(active_adapters[0])
        else:
            active_name = str(getattr(model, "active_adapter", None) or "default")
        cfg = peft_cfgs.get(active_name) or next(iter(peft_cfgs.values()))

    reasons: list[str] = []
    if bool(getattr(cfg, "use_dora", False)):
        reasons.append("use_dora=True is unsupported by vLLM LoRA")
    bias_val = str(getattr(cfg, "bias", "none") or "none").strip().lower()
    if bias_val != "none":
        reasons.append(f"bias={bias_val!r} is unsupported by vLLM LoRA (requires 'none')")
    if bool(getattr(cfg, "modules_to_save", None)):
        reasons.append(f"modules_to_save={getattr(cfg, 'modules_to_save')!r} is not loaded by vLLM LoRA")
    if bool(getattr(cfg, "trainable_token_indices", None)):
        reasons.append("trainable_token_indices is not loaded by vLLM LoRA")

    base_r = int(getattr(cfg, "r", 0) or fallback_rank or 32)
    rank_pattern = getattr(cfg, "rank_pattern", None)
    pattern_ranks = (
        [int(v) for v in rank_pattern.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if isinstance(rank_pattern, Mapping)
        else []
    )
    max_effective_rank = max([base_r, *pattern_ranks]) if pattern_ranks else base_r
    if vllm_lora_rank(max_effective_rank) is None:
        reasons.append(
            f"max effective LoRA rank {max_effective_rank} exceeds vLLM maximum supported rank (512)"
        )

    if reasons:
        raise ActuatorRefusal(
            "Sequential vLLM cannot serve this LoRA adapter: " + "; ".join(reasons) + ". "
            "Use plain LoRA (use_dora=False, bias='none', no modules_to_save, max rank <= 512).",
            code="compat_conflict",
            facts={"max_lora_rank": max_effective_rank, "reasons": reasons},
        )
    return max_effective_rank


_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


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
    """Decide whether to publish a round checkpoint honoring ``save_strategy`` and ``save_steps``.

    ALWAYS returns ``True`` on explicit ``--stop-after-round`` (``will_stop``) or final step
    (``cur_step >= max_steps``).
    """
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
    output_dir: Path,
    *,
    save_total_limit: int | None,
    keep_dir: Path | None = None,
) -> list[Path]:
    """Delete oldest ``checkpoint-<N>`` directories exceeding ``save_total_limit``."""
    if save_total_limit is None or isinstance(save_total_limit, bool) or int(save_total_limit) < 1:
        return []
    limit = int(save_total_limit)
    keep_resolved = keep_dir.resolve() if keep_dir is not None else None
    found: list[tuple[int, Path]] = []
    if not output_dir.is_dir():
        return []
    for entry in output_dir.iterdir():
        if not entry.is_dir():
            continue
        m = _CKPT_DIR_RE.match(entry.name)
        if m:
            found.append((int(m.group(1)), entry))
    found.sort(key=lambda item: item[0])
    removed: list[Path] = []
    while len(found) > limit:
        _, oldest = found.pop(0)
        if keep_resolved is not None:
            try:
                if oldest.resolve() == keep_resolved:
                    continue
            except OSError:
                pass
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


_DEFAULT_NATIVE_SHARD_BYTES = 5 * (1024**3)


def _is_exportable_callback(cb: Any) -> bool:
    """Whether ``cb`` participates in HF ``ExportableState`` / ``state()`` persistence."""
    if not callable(getattr(cb, "state", None)):
        return False
    tc_mod = sys.modules.get("transformers.trainer_callback")
    if tc_mod is not None:
        exp_cls = getattr(tc_mod, "ExportableState", None)
        if exp_cls is not None and isinstance(cb, exp_cls):
            return True
    if any(cls.__name__ == "ExportableState" for cls in type(cb).__mro__):
        return True
    return callable(getattr(cb, "load_state", None))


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
            if callable(getattr(cb, "load_state", None)):
                cb.load_state(cb_data)
                restored += 1
            elif isinstance(cb_data, Mapping):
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
                restored += 1
    return restored


def _validate_full_weight_coverage(
    model: Any,
    *,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    ckpt: Path,
) -> None:
    """Enforce 100% full-weight checkpoint key coverage (modulo tied ``lm_head.weight``)."""
    unexpected = sorted(set(unexpected_keys))
    if unexpected:
        raise RuntimeError(
            f"Sequential full-weight checkpoint {ckpt} contains {len(unexpected)} unexpected "
            f"weight key(s) (first 5: {unexpected[:5]}); refusing partial or converted-format "
            "weight restore."
        )
    missing = sorted(set(missing_keys))
    if not missing:
        return
    cfg = getattr(model, "config", None)
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
    if tie_emb and missing == ["lm_head.weight"]:
        if callable(getattr(model, "tie_weights", None)):
            model.tie_weights()
        return
    raise RuntimeError(
        f"Sequential full-weight checkpoint {ckpt} is missing {len(missing)} required "
        f"weight key(s) (first 5: {missing[:5]}); refusing incomplete weight restore."
    )


def _tensor_storage_key(tensor: Any) -> int | None:
    """Return a storage identity key for shared-storage detection before safetensors save."""
    try:
        return int(tensor.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001
        pass
    try:
        return int(tensor.data_ptr())
    except Exception:  # noqa: BLE001
        return None


def _save_native_full_weights(
    model: Any,
    dest_dir: Path,
    *,
    max_shard_size_bytes: int = _DEFAULT_NATIVE_SHARD_BYTES,
    save_file_fn: Callable[..., Any] | None = None,
) -> str:
    """Save native training ``state_dict()`` directly to safetensors without format conversion.

    Avoids Transformers ``save_pretrained`` weight-layout conversions (e.g. Mixtral expert
    repacking) so full-weight sequential checkpoints restore with 100% native key coverage.
    Also writes ``config.json`` (and ``generation_config.json`` if present).
    """
    if save_file_fn is None:
        from safetensors.torch import save_file as save_file_fn

    dest_dir.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "config", None)
    if cfg is not None and callable(getattr(cfg, "save_pretrained", None)):
        cfg.save_pretrained(str(dest_dir))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and callable(getattr(gen_cfg, "save_pretrained", None)):
        gen_cfg.save_pretrained(str(dest_dir))

    raw_sd = model.state_dict()
    shard_limit = max(1, int(max_shard_size_bytes))

    shards: list[list[tuple[str, Any, int]]] = []
    cur_shard: list[tuple[str, Any, int]] = []
    cur_bytes = 0
    total_bytes = 0
    for key, val in raw_sd.items():
        tensor = val
        if callable(getattr(tensor, "detach", None)):
            tensor = tensor.detach()
        if callable(getattr(tensor, "cpu", None)):
            tensor = tensor.cpu()
        if callable(getattr(tensor, "contiguous", None)):
            tensor = tensor.contiguous()
        if callable(getattr(tensor, "numel", None)) and callable(
            getattr(tensor, "element_size", None)
        ):
            nbytes = int(tensor.numel()) * int(tensor.element_size())
        else:
            nbytes = 0
        total_bytes += nbytes
        if cur_shard and cur_bytes + nbytes > shard_limit:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append((str(key), tensor, nbytes))
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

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

    if len(shards) <= 1:
        shard_dict = _prepare_shard_dict(shards[0]) if shards else {}
        save_file_fn(shard_dict, str(dest_dir / "model.safetensors"), metadata={"format": "pt"})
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
        json.dumps(index_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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
    missing_keys = sorted(expected_keys - loaded_keys)
    _validate_full_weight_coverage(
        model,
        missing_keys=missing_keys,
        unexpected_keys=sorted(unexpected_keys),
        ckpt=ckpt,
    )


_SEQUENTIAL_TRAINER_CLS_CACHE: type[Any] | None = None


def get_sequential_grpo_trainer_class() -> type[Any]:
    """Build and cache ``SequentialGRPOTrainer(GRPOTrainer)`` lazily (zero top-level torch)."""
    global _SEQUENTIAL_TRAINER_CLS_CACHE
    if _SEQUENTIAL_TRAINER_CLS_CACHE is not None:
        return _SEQUENTIAL_TRAINER_CLS_CACHE

    import torch
    from transformers.trainer_utils import TrainOutput
    from trl import GRPOTrainer

    from actuator.adapters.trl.async_grpo import (
        OffPolicyLossConfig,
        Trajectory,
        _collate_trajectories,
        _reference_adapter_context,
        _tokenize_prompt,
        _trim_pad_columns,
        compute_off_policy_loss,
        is_peft_model,
        pack_dynamic_microbatches,
    )
    from actuator.errors import ActuatorRefusal

    class SequentialGRPOTrainer(GRPOTrainer):
        """1-GPU stop-and-swap GRPO trainer with pluggable rollout backend and sequential judge.

        Round loop:
        1. Export policy (LoRA adapter or weights) + ``pause_trainer_for_rollout`` (CPU offload
           + ``torch.cuda.empty_cache()``).
        2. Start ``rollout_backend`` (default: :class:`ManagedVLLMRolloutBackend` with
           ``PIECEWISE`` CUDA graphs) -> collect rollouts + mandatory
           ``sampling_per_token_logps`` -> stop backend & verify 0 leaked GPU PIDs / VRAM.
        3. Score deterministic ``reward_funcs`` + optional sequential non-same-family
           :class:`SequentialJudgeRunner` (boot judge -> grade -> stop judge & verify 0 leaks).
        4. Verify GPU teardown clear -> ``resume_trainer_after_rollout`` -> compute advantages ->
           off-policy GRPO IS updates through ``compute_loss`` + ``on_pre_optimizer_step`` ->
           atomic staged checkpoint + ``sequential_state.json`` (supporting ``--stop-after-round``
           and clean resume).
        """

        actuator_vllm_mode: str = "sequential"

        def __init__(
            self,
            *args: Any,
            sequential_config: SequentialGRPOConfig,
            rollout_backend: RolloutBackend | None = None,
            pause_hook: PauseHook | None = None,
            resume_hook: ResumeHook | None = None,
            judge_runner: SequentialJudgeRunner | None = None,
            **kwargs: Any,
        ) -> None:
            grpo_args = kwargs.get("args")
            if kwargs.get("environment_factory") is not None or kwargs.get("tools"):
                raise ActuatorRefusal(
                    "SequentialGRPOTrainer does not support multi-turn environment_factory or "
                    "tool-calling rollouts; use training.vllm_mode: async or colocate.",
                    code="compat_conflict",
                )
            if grpo_args is not None:
                if getattr(grpo_args, "load_best_model_at_end", False):
                    raise ActuatorRefusal(
                        "SequentialGRPOTrainer does not support load_best_model_at_end / "
                        "select_best / early_stop; remove them or switch to vllm_mode: colocate "
                        "or server.",
                        code="compat_conflict",
                    )
                if getattr(grpo_args, "use_adaptive_entropy", False):
                    raise ActuatorRefusal(
                        "SequentialGRPOTrainer does not support adaptive entropy "
                        "(use_adaptive_entropy); set fixed entropy_coef or switch to vllm_mode: "
                        "colocate or server.",
                        code="compat_conflict",
                    )
                if getattr(grpo_args, "use_vllm", False):
                    grpo_args.use_vllm = False

            self.sequential_config = sequential_config
            is_vllm_backend = str(sequential_config.rollout_backend_kind or "vllm").strip().lower() == "vllm"
            self.actuator_vllm_mode = "sequential" if is_vllm_backend else None
            self._custom_rollout_backend = rollout_backend
            self._pause_hook = pause_hook
            self._resume_hook = resume_hook
            self._custom_judge_runner = judge_runner
            self._tokens_seen = 0
            self.actuator_sequential: dict[str, Any] = {
                "vllm_mode": "sequential" if is_vllm_backend else None,
                "rollout_backend": str(sequential_config.rollout_backend_kind or "vllm"),
                "cudagraph_mode": (
                    "EAGER" if sequential_config.enforce_eager else sequential_config.cudagraph_mode
                )
                if is_vllm_backend
                else None,
                "completed_rounds": 0,
                "global_step": 0,
                "stopped_after_round": None,
                "judge_model": (
                    sequential_config.sequential_judge_model_id
                    or sequential_config.sequential_judge_model
                ),
                "rounds": [],
            }
            super().__init__(*args, **kwargs)
            # Keep self.loss_type on a TRL-recognized lowercase name for eval() safety.
            from actuator.recipes.schema import _TRL_GRPO_LOSSES

            trl_loss = str(getattr(self, "loss_type", "dapo")).strip().lower()
            if trl_loss not in _TRL_GRPO_LOSSES:
                self.loss_type = "dapo"
            eff_entropy_coef = float(
                getattr(self, "entropy_coef", getattr(self.args, "entropy_coef", 0.0)) or 0.0
            )
            if eff_entropy_coef > 0.0:
                self._entropy_bonus_enabled = True

        def compute_loss(
            self,
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if not (isinstance(inputs, Mapping) and inputs.get("_actuator_sequential_microbatch") is True):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            logits_to_keep = int(inputs["logits_to_keep"])
            completion_mask = inputs["completion_mask"]
            sampling_logps_t = inputs["sampling_per_token_logps"]
            advantages_t = inputs["advantages"]
            ref_logps_t = inputs.get("ref_per_token_logps")
            loss_cfg = inputs["loss_cfg"]
            weight_normalizer = float(inputs["weight_normalizer"])
            entropy_denom = float(inputs["entropy_denominator"])
            entropy_coef = float(inputs.get("entropy_coef", 0.0) or 0.0)
            aux_weight = float(inputs.get("aux_weight", 1.0) or 1.0)
            metrics_out = inputs.get("_metrics_out")

            if entropy_coef > 0.0:
                self._entropy_bonus_enabled = True

            per_token_logps, entropies, aux_loss = self._get_per_token_logps_and_entropies(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                compute_entropy=True,
                compute_aux_loss=getattr(self, "aux_loss_enabled", False),
            )
            loss, lm = compute_off_policy_loss(
                trainer_logprobs=per_token_logps,
                inference_logprobs=sampling_logps_t,
                advantages=advantages_t,
                loss_mask=completion_mask,
                config=loss_cfg,
                ref_logprobs=ref_logps_t,
                weight_normalizer=weight_normalizer,
            )
            mask_bool = completion_mask.bool()
            has_tokens = bool(mask_bool.any())
            if entropies is not None and has_tokens:
                if entropy_coef > 0.0:
                    ent_bonus = (
                        entropies * completion_mask.to(dtype=entropies.dtype)
                    ).sum() / max(entropy_denom, 1.0)
                    loss = loss - entropy_coef * ent_bonus
                if isinstance(metrics_out, dict):
                    metrics_out["entropy"] = float(entropies[mask_bool].detach().mean().item())
            if getattr(self, "aux_loss_enabled", False) and aux_loss is not None:
                coef = float(
                    getattr(self, "router_aux_loss_coef", getattr(self, "aux_loss_coef", 0.0))
                )
                loss = loss + coef * aux_weight * aux_loss

            if isinstance(metrics_out, dict):
                metrics_out.update(lm)
            return (loss, None) if return_outputs else loss

        def _export_policy_for_rollout(
            self, round_dir: Path, *, round_idx: int
        ) -> tuple[Path | None, bool]:
            unwrapped = self.accelerator.unwrap_model(self.model)
            is_vllm_backend = (
                str(self.sequential_config.rollout_backend_kind or "vllm").strip().lower() == "vllm"
            )
            if is_peft_model(unwrapped):
                if is_vllm_backend:
                    _validate_sequential_lora_for_vllm(
                        unwrapped, fallback_rank=self.sequential_config.lora_r
                    )
                dest = round_dir / "vllm_lora"
                dest.mkdir(parents=True, exist_ok=True)
                save_kwargs: dict[str, Any] = {}
                peft_cfgs = getattr(unwrapped, "peft_config", None)
                if isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs:
                    active_name = getattr(unwrapped, "active_adapter", None)
                    if not isinstance(active_name, str) or not active_name or active_name == "reference":
                        active_name = "default"
                    try:
                        save_sig = inspect.signature(unwrapped.save_pretrained).parameters
                    except (TypeError, ValueError):
                        save_sig = {}
                    if "selected_adapters" in save_sig:
                        save_kwargs["selected_adapters"] = [active_name]
                unwrapped.save_pretrained(str(dest), **save_kwargs)
                base_m = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
                gguf_manifest = getattr(base_m, "_actuator_gguf_manifest", None) or getattr(
                    unwrapped, "_actuator_gguf_manifest", None
                )
                if gguf_manifest is not None:
                    from actuator.compress._gguf_contracts import write_gguf_base_manifest

                    write_gguf_base_manifest(dest, gguf_manifest)
                return dest, True

            # Full-weight model: Round 1 at step 0 matches the base snapshot on disk directly.
            if self.state.global_step == 0 and round_idx == 1:
                return None, False
            out_dir = Path(self.args.output_dir)
            dest = out_dir / "_sequential_policy_weights"
            stage_dest = out_dir / f".tmp-seq-policy-{uuid.uuid4().hex[:8]}"
            stage_dest.mkdir(parents=True, exist_ok=True)
            try:
                unwrapped.save_pretrained(str(stage_dest), safe_serialization=True)
                if self.processing_class is not None and hasattr(
                    self.processing_class, "save_pretrained"
                ):
                    self.processing_class.save_pretrained(str(stage_dest))
                _publish_staged_dir_atomic(stage_dest, dest)
            except BaseException:
                shutil.rmtree(stage_dest, ignore_errors=True)
                raise
            return dest, False

        def _save_round_checkpoint(
            self,
            *,
            completed_rounds: int,
            cursor: int,
            order: list[int],
            rng: random.Random,
            round_history: list[dict[str, Any]],
            stopped_after_round: int | None,
            work_dir: Path | None = None,
        ) -> Path:
            out_dir = Path(self.args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            step = int(self.state.global_step)
            ckpt_dir = out_dir / f"checkpoint-{step}"
            stage_dir = out_dir / f".tmp-checkpoint-{step}-{uuid.uuid4().hex[:8]}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            try:
                unwrapped = self.accelerator.unwrap_model(self.model)
                if is_peft_model(unwrapped):
                    save_kwargs: dict[str, Any] = {}
                    peft_cfgs = getattr(unwrapped, "peft_config", None)
                    if isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs:
                        active_name = getattr(unwrapped, "active_adapter", None)
                        if (
                            not isinstance(active_name, str)
                            or not active_name
                            or active_name == "reference"
                        ):
                            active_name = "default"
                        try:
                            save_sig = inspect.signature(unwrapped.save_pretrained).parameters
                        except (TypeError, ValueError):
                            save_sig = {}
                        if "selected_adapters" in save_sig:
                            save_kwargs["selected_adapters"] = [active_name]
                    unwrapped.save_pretrained(str(stage_dir), **save_kwargs)
                    base_m = (
                        unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
                    )
                    gguf_manifest = getattr(base_m, "_actuator_gguf_manifest", None) or getattr(
                        unwrapped, "_actuator_gguf_manifest", None
                    )
                    if gguf_manifest is not None:
                        from actuator.compress._gguf_contracts import write_gguf_base_manifest

                        write_gguf_base_manifest(stage_dir, gguf_manifest)
                    ckpt_format = "peft_adapter"
                else:
                    ckpt_format = _save_native_full_weights(unwrapped, stage_dir)
                if self.processing_class is not None and hasattr(
                    self.processing_class, "save_pretrained"
                ):
                    self.processing_class.save_pretrained(str(stage_dir))

                if self.optimizer is not None:
                    torch.save(self.optimizer.state_dict(), stage_dir / "optimizer.pt")
                if self.lr_scheduler is not None:
                    torch.save(self.lr_scheduler.state_dict(), stage_dir / "scheduler.pt")

                cb_list = getattr(getattr(self, "callback_handler", None), "callbacks", ()) or ()
                saved_callbacks = _snapshot_exportable_callbacks(cb_list)
                self.state.stateful_callbacks = dict(saved_callbacks)
                self.state.save_to_json(str(stage_dir / "trainer_state.json"))

                rng_version, rng_internal, rng_gauss = rng.getstate()
                backend_kind = (
                    str(self.sequential_config.rollout_backend_kind or "vllm").strip().lower()
                )
                seq_state = {
                    "vllm_mode": "sequential" if backend_kind == "vllm" else None,
                    "rollout_backend_kind": backend_kind,
                    "checkpoint_format": ckpt_format,
                    "completed_rounds": int(completed_rounds),
                    "global_step": step,
                    "cursor": int(cursor),
                    "order": [int(i) for i in order],
                    "rng_state": [int(rng_version), [int(x) for x in rng_internal], rng_gauss],
                    "tokens_seen": int(self._tokens_seen),
                    "stopped_after_round": stopped_after_round,
                    "stateful_callbacks": saved_callbacks,
                    "round_history": list(round_history),
                }
                save_sequential_state(stage_dir, seq_state)

                _publish_staged_dir_atomic(stage_dir, ckpt_dir)
            except BaseException:
                shutil.rmtree(stage_dir, ignore_errors=True)
                raise

            _rotate_checkpoints(
                out_dir,
                save_total_limit=getattr(self.args, "save_total_limit", None),
                keep_dir=ckpt_dir,
            )
            if work_dir is not None:
                _cleanup_transient_lora_dirs(work_dir)
            return ckpt_dir

        def _restore_from_checkpoint(
            self,
            checkpoint_path: str | Path,
            *,
            n_rows: int,
            device: Any,
        ) -> tuple[int, int, list[int], random.Random | None, list[dict[str, Any]]]:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_dir():
                raise FileNotFoundError(f"Sequential resume checkpoint not found: {ckpt}")

            unwrapped = self.accelerator.unwrap_model(self.model)
            if is_peft_model(unwrapped):
                has_adapter = (ckpt / "adapter_model.safetensors").is_file() or (
                    ckpt / "adapter_model.bin"
                ).is_file()
                if not has_adapter:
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
                adapter_weights = load_peft_weights(str(ckpt))
                set_peft_model_state_dict(unwrapped, adapter_weights, adapter_name=active_name)
            elif (ckpt / "model.safetensors.index.json").is_file():
                _load_sharded_full_weights(
                    unwrapped, ckpt, index_path=ckpt / "model.safetensors.index.json"
                )
                unwrapped.to(device)
            elif (ckpt / "pytorch_model.bin.index.json").is_file():
                _load_sharded_full_weights(
                    unwrapped, ckpt, index_path=ckpt / "pytorch_model.bin.index.json"
                )
                unwrapped.to(device)
            elif (ckpt / "model.safetensors").is_file():
                from safetensors.torch import load_file

                sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
                load_res = unwrapped.load_state_dict(sd, strict=False)
                _validate_full_weight_coverage(
                    unwrapped,
                    missing_keys=getattr(load_res, "missing_keys", ()),
                    unexpected_keys=getattr(load_res, "unexpected_keys", ()),
                    ckpt=ckpt,
                )
                unwrapped.to(device)
            elif (ckpt / "pytorch_model.bin").is_file():
                sd = torch.load(ckpt / "pytorch_model.bin", map_location="cpu", weights_only=True)
                load_res = unwrapped.load_state_dict(sd, strict=False)
                _validate_full_weight_coverage(
                    unwrapped,
                    missing_keys=getattr(load_res, "missing_keys", ()),
                    unexpected_keys=getattr(load_res, "unexpected_keys", ()),
                    ckpt=ckpt,
                )
                unwrapped.to(device)
            else:
                raise FileNotFoundError(
                    f"Sequential resume checkpoint {ckpt} is missing model weights "
                    "(expected model.safetensors, pytorch_model.bin, or sharded index.json)."
                )

            opt_file = ckpt / "optimizer.pt"
            if self.optimizer is not None and opt_file.is_file():
                opt_sd = torch.load(opt_file, map_location="cpu", weights_only=False)
                self.optimizer.load_state_dict(opt_sd)
                inner_opt = getattr(self.optimizer, "optimizer", self.optimizer)
                opt_defaults = getattr(inner_opt, "defaults", None)
                keep_step_cpu = not bool(
                    isinstance(opt_defaults, Mapping)
                    and (opt_defaults.get("fused") or opt_defaults.get("capturable"))
                )
                for p_state in self.optimizer.state.values():
                    if isinstance(p_state, dict):
                        for k, v in list(p_state.items()):
                            if isinstance(v, torch.Tensor):
                                if k == "step" and v.ndim == 0 and keep_step_cpu:
                                    if v.device.type != "cpu":
                                        p_state[k] = v.to("cpu")
                                    continue
                                p_state[k] = v.to(device)

            sch_file = ckpt / "scheduler.pt"
            if self.lr_scheduler is not None and sch_file.is_file():
                sch_sd = torch.load(sch_file, map_location="cpu", weights_only=False)
                self.lr_scheduler.load_state_dict(sch_sd)

            state_file = ckpt / "trainer_state.json"
            ts_doc: dict[str, Any] = {}
            if state_file.is_file():
                loaded_ts = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(loaded_ts, dict):
                    ts_doc = loaded_ts
                    self.state.global_step = int(ts_doc.get("global_step", self.state.global_step))
                    if isinstance(ts_doc.get("log_history"), list):
                        self.state.log_history = list(ts_doc["log_history"])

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
                self.state.stateful_callbacks = dict(saved_callbacks)
                cb_list = getattr(getattr(self, "callback_handler", None), "callbacks", ()) or ()
                _restore_exportable_callbacks(cb_list, saved_callbacks)

            completed_rounds = int(seq_state["completed_rounds"])
            self.state.global_step = int(seq_state["global_step"])
            self._tokens_seen = int(seq_state.get("tokens_seen", 0))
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
            round_history = list(seq_state.get("round_history") or ())
            return completed_rounds, cursor, saved_order, rng, round_history

        def _build_off_policy_loss_config(self) -> OffPolicyLossConfig:
            cfg = self.sequential_config
            live_beta = float(getattr(self, "beta", getattr(self.args, "beta", 0.0)) or 0.0)
            loss_name = str(cfg.loss_type or "icepop").strip().lower()
            eps_low = float(getattr(self.args, "epsilon", 0.2) or 0.2)
            eps_high = float(getattr(self.args, "epsilon_high", None) or eps_low)
            if loss_name in ("ppo", "dapo", "dr_grpo"):
                ratio_low = max(1e-4, 1.0 - eps_low)
                ratio_high = 1.0 + eps_high
            else:
                ratio_low = float(cfg.ratio_low)
                ratio_high = float(cfg.ratio_high)
            return OffPolicyLossConfig(
                loss_type=loss_name,  # type: ignore[arg-type]
                ratio_low=ratio_low,
                ratio_high=ratio_high,
                ipo_eps=float(cfg.ipo_eps),
                max_importance_ratio=float(cfg.max_importance_ratio),
                beta=live_beta,
                max_completion_length=int(getattr(self, "max_completion_length", 512) or 512),
                seq_veto_threshold=cfg.seq_veto_threshold,
            )

        def _score_rollouts(
            self,
            rollouts: Sequence[SequentialRolloutResult],
            *,
            judge_result: SequentialJudgeResult | None,
            round_idx: int = 0,
        ) -> tuple[list[list[float | None]], dict[str, Any]]:
            flat_prompts: list[Any] = []
            flat_completions: list[Any] = []
            flat_comp_ids: list[list[int]] = []
            flat_rows: list[Mapping[str, Any]] = []
            flat_finish_reasons: list[str] = []
            flat_truncated: list[bool] = []
            flat_group_ids: list[int] = []

            for g_idx, res in enumerate(rollouts):
                is_conv = isinstance(res.raw_prompt, list)
                for gen in res.generations:
                    flat_prompts.append(res.raw_prompt)
                    flat_completions.append(
                        [{"role": "assistant", "content": gen.text}] if is_conv else gen.text
                    )
                    flat_comp_ids.append(list(gen.token_ids))
                    flat_rows.append(res.row)
                    f_reason = str(getattr(gen, "finish_reason", "") or "")
                    flat_finish_reasons.append(f_reason)
                    flat_truncated.append(f_reason.strip().lower() == "length")
                    flat_group_ids.append(g_idx)

            n_total = len(flat_completions)
            rule_sums = [0.0] * n_total
            rule_scored_counts = [0] * n_total
            has_rule_funcs = bool(self.reward_funcs)
            if has_rule_funcs:
                raw_weights = getattr(self, "reward_weights", None)
                if raw_weights is not None and len(raw_weights) == len(self.reward_funcs):
                    weights = [float(w) for w in raw_weights]
                else:
                    weights = [1.0] * len(self.reward_funcs)
                for fn, weight in zip(self.reward_funcs, weights, strict=True):
                    vals = _call_reward_func(
                        fn,
                        prompts=flat_prompts,
                        completions=flat_completions,
                        completion_ids=flat_comp_ids,
                        rows=flat_rows,
                        finish_reasons=flat_finish_reasons,
                        truncated=flat_truncated,
                        group_ids=flat_group_ids,
                        answer_judge=None,
                        trainer_state=getattr(self, "state", None),
                    )
                    for idx, v in enumerate(vals):
                        if v is not None:
                            rule_sums[idx] += weight * float(v)
                            rule_scored_counts[idx] += 1

            grouped_rewards: list[list[float | None]] = []
            flat_pos = 0
            all_rule_vals: list[float] = []
            all_combined_vals: list[float] = []
            unscored_count = 0
            for g_idx, res in enumerate(rollouts):
                g_scores: list[float | None] = []
                has_ref = _extract_reference_answer(res.row) is not None
                for s_idx in range(len(res.generations)):
                    r_rule: float | None = (
                        rule_sums[flat_pos] if rule_scored_counts[flat_pos] > 0 else None
                    )
                    if r_rule is not None:
                        all_rule_vals.append(r_rule)
                    r_judge = (
                        judge_result.scores[g_idx][s_idx]
                        if judge_result is not None
                        else None
                    )
                    combined: float | None
                    if r_judge is not None:
                        if r_rule is None:
                            combined = float(r_judge)
                        elif has_ref and 0.0 <= r_rule <= 1.0:
                            combined = max(float(r_rule), float(r_judge))
                        else:
                            combined = 0.5 * float(r_rule) + 0.5 * float(r_judge)
                    elif r_rule is not None:
                        combined = float(r_rule)
                    else:
                        combined = None

                    g_scores.append(combined)
                    if combined is None:
                        unscored_count += 1
                    else:
                        all_combined_vals.append(combined)
                    flat_pos += 1
                grouped_rewards.append(g_scores)

            if n_total > 0 and not all_combined_vals:
                raise RuntimeError(
                    f"Sequential GRPO round {round_idx} produced zero valid scored trajectories "
                    f"({unscored_count}/{n_total} unscored); refusing to train on unscored rollouts."
                )

            mean_comb = (sum(all_combined_vals) / len(all_combined_vals)) if all_combined_vals else 0.0
            var_comb = (
                sum((v - mean_comb) ** 2 for v in all_combined_vals) / len(all_combined_vals)
                if all_combined_vals
                else 0.0
            )
            stats = {
                "reward_mean": round(mean_comb, 6),
                "reward_std": round(math.sqrt(max(0.0, var_comb)), 6),
                "scored_count": len(all_combined_vals),
                "unscored_count": unscored_count,
                "rule_reward_mean": (
                    round(sum(all_rule_vals) / len(all_rule_vals), 6) if all_rule_vals else None
                ),
                "judge_reward_mean": (
                    round(judge_result.mean_score, 6)
                    if (judge_result is not None and judge_result.mean_score is not None)
                    else None
                ),
                "judge_graded_count": judge_result.graded_count if judge_result is not None else 0,
                "judge_parse_failures": (
                    judge_result.parse_failures if judge_result is not None else 0
                ),
            }
            return grouped_rewards, stats

        def _run_off_policy_update(
            self,
            trajectories: Sequence[Trajectory],
            *,
            device: Any,
            max_steps: int,
            round_idx: int,
            reward_stats: Mapping[str, Any],
        ) -> tuple[dict[str, float], int, float]:
            valid_trajs = [
                t for t in trajectories if getattr(t, "ok", True) and any(t.loss_mask)
            ]
            if not valid_trajs:
                raise RuntimeError(
                    f"Sequential GRPO round {round_idx} has zero valid scored trajectories with "
                    "active completion tokens; refusing to perform an empty update."
                )

            tokenizer = self.processing_class
            pad_id = int(
                getattr(tokenizer, "pad_token_id", None)
                or getattr(tokenizer, "eos_token_id", None)
                or 0
            )
            num_iterations = max(1, int(getattr(self.args, "num_iterations", 1) or 1))
            per_dev_bs = max(1, int(getattr(self.args, "per_device_train_batch_size", 1) or 1))
            loss_cfg = self._build_off_policy_loss_config()
            unwrapped = self.accelerator.unwrap_model(self.model)

            total_active_tokens = sum(
                sum(1 for m in t.loss_mask if m) for t in valid_trajs
            )
            if total_active_tokens <= 0:
                raise RuntimeError(
                    f"Sequential GRPO round {round_idx} has zero active completion tokens; "
                    "refusing to perform an empty update."
                )
            if loss_cfg.loss_type == "dr_grpo" and loss_cfg.max_completion_length:
                shared_denom = max(
                    float(len(valid_trajs) * int(loss_cfg.max_completion_length)),
                    1e-8,
                )
            else:
                shared_denom = float(max(1, total_active_tokens))
            entropy_denom = float(max(1, total_active_tokens))
            entropy_coef = float(
                getattr(self, "entropy_coef", getattr(self.args, "entropy_coef", 0.0)) or 0.0
            )

            # Group valid trajectories into microbatches (token-budgeted or fixed per-device batch).
            if self.sequential_config.microbatch_tokens is not None:
                lengths = [
                    len(t.prompt_token_ids) + len(t.completion_token_ids) for t in valid_trajs
                ]
                mb_indices = pack_dynamic_microbatches(
                    lengths,
                    max_tokens_per_microbatch=int(self.sequential_config.microbatch_tokens),
                )
            else:
                mb_indices = [
                    list(range(i, min(i + per_dev_bs, len(valid_trajs))))
                    for i in range(0, len(valid_trajs), per_dev_bs)
                ]

            self.model.train()
            last_metrics: dict[str, float] = {}
            round_loss_sum = 0.0
            steps_done = 0

            for _iter_idx in range(num_iterations):
                if self.state.global_step >= max_steps or self.control.should_training_stop:
                    break
                self.control = self.callback_handler.on_step_begin(
                    self.args, self.state, self.control
                )
                if self.control.should_training_stop:
                    break

                self.optimizer.zero_grad(set_to_none=True)
                iter_loss = 0.0
                iter_tokens = 0
                tok_metric_sums: dict[str, float] = {}
                tok_metric_weights: dict[str, float] = {}
                seq_metric_sums: dict[str, float] = {}
                seq_metric_weights: dict[str, float] = {}

                prev_ga = getattr(self, "current_gradient_accumulation_steps", 1)
                self.current_gradient_accumulation_steps = 1
                try:
                    for idxs in mb_indices:
                        sub_trajs = [valid_trajs[i] for i in idxs]
                        collated = _collate_trajectories(
                            sub_trajs,
                            pad_token_id=pad_id,
                            device=device,
                        )
                        prompt_ids = collated["prompt_ids"]
                        prompt_mask = collated["prompt_mask"]
                        completion_ids = collated["completion_ids"]
                        completion_mask = collated["completion_mask"]
                        sampling_logps_t = collated["sampling_per_token_logps"]
                        advantages_t = collated["advantages"]

                        (
                            prompt_ids,
                            prompt_mask,
                            completion_ids,
                            completion_mask,
                            logits_to_keep,
                            (sampling_logps_t,),
                        ) = _trim_pad_columns(
                            prompt_ids,
                            prompt_mask,
                            completion_ids,
                            completion_mask,
                            sampling_logps_t,
                        )

                        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
                        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
                        iter_tokens += int(attention_mask.sum().item())
                        mb_active_tokens = float(int(completion_mask.bool().sum().item()))

                        ref_logps_t: Any = None
                        live_beta = float(getattr(self, "beta", loss_cfg.beta) or 0.0)
                        if live_beta != loss_cfg.beta:
                            loss_cfg = dataclass_replace(loss_cfg, beta=live_beta)
                        if loss_cfg.beta > 0.0:
                            if is_peft_model(unwrapped):
                                with torch.no_grad(), _reference_adapter_context(unwrapped):
                                    ref_logps_t, _, _ = self._get_per_token_logps_and_entropies(
                                        self.model,
                                        input_ids,
                                        attention_mask,
                                        logits_to_keep,
                                        compute_entropy=False,
                                        compute_aux_loss=False,
                                    )
                            elif getattr(self, "ref_model", None) is not None:
                                with torch.no_grad():
                                    ref_logps_t, _, _ = self._get_per_token_logps_and_entropies(
                                        self.ref_model,
                                        input_ids,
                                        attention_mask,
                                        logits_to_keep,
                                        compute_entropy=False,
                                        compute_aux_loss=False,
                                    )

                        mb_metrics: dict[str, float] = {}
                        mb_inputs = {
                            "_actuator_sequential_microbatch": True,
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "logits_to_keep": logits_to_keep,
                            "completion_mask": completion_mask,
                            "sampling_per_token_logps": sampling_logps_t,
                            "advantages": advantages_t,
                            "ref_per_token_logps": ref_logps_t,
                            "loss_cfg": loss_cfg,
                            "weight_normalizer": shared_denom,
                            "entropy_denominator": entropy_denom,
                            "entropy_coef": entropy_coef,
                            "aux_weight": mb_active_tokens / float(max(1, total_active_tokens)),
                            "_metrics_out": mb_metrics,
                        }
                        with self.compute_loss_context_manager():
                            loss = self.compute_loss(self.model, mb_inputs)

                        self.accelerator.backward(loss)
                        iter_loss += float(loss.detach().item())
                        mb_w_tok = max(mb_active_tokens, 1.0)
                        mb_w_seq = float(len(sub_trajs))
                        for mk, mv in mb_metrics.items():
                            if mk in ("veto_seq_fraction",):
                                seq_metric_sums[mk] = seq_metric_sums.get(mk, 0.0) + float(mv) * mb_w_seq
                                seq_metric_weights[mk] = seq_metric_weights.get(mk, 0.0) + mb_w_seq
                            elif mk in ("pre_rs_token_count", "veto_seq_count"):
                                seq_metric_sums[mk] = seq_metric_sums.get(mk, 0.0) + float(mv)
                                seq_metric_weights[mk] = 1.0
                            elif mk == "mismatch_max":
                                prev_max = tok_metric_sums.get(mk, float("-inf"))
                                tok_metric_sums[mk] = max(prev_max, float(mv))
                                tok_metric_weights[mk] = 1.0
                            else:
                                tok_metric_sums[mk] = tok_metric_sums.get(mk, 0.0) + float(mv) * mb_w_tok
                                tok_metric_weights[mk] = tok_metric_weights.get(mk, 0.0) + mb_w_tok
                finally:
                    self.current_gradient_accumulation_steps = prev_ga

                # Read live args.max_grad_norm (SafetyGuard.attach_trainer sets it to 0.0 when
                # ZClip owns clipping inside on_pre_optimizer_step).
                live_max_grad_norm = float(getattr(self.args, "max_grad_norm", 1.0) or 0.0)
                if live_max_grad_norm > 0.0:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), live_max_grad_norm)

                self.control = self.callback_handler.on_pre_optimizer_step(
                    self.args, self.state, self.control
                )
                if self.control.should_training_stop:
                    self.optimizer.zero_grad(set_to_none=True)
                    break

                self.optimizer.step()
                if hasattr(self.callback_handler, "on_optimizer_step"):
                    self.control = self.callback_handler.on_optimizer_step(
                        self.args, self.state, self.control
                    )
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

                self._tokens_seen += iter_tokens
                self.state.global_step += 1
                self.state.epoch = float(self.state.global_step) / float(max_steps)
                steps_done += 1
                round_loss_sum += iter_loss

                step_metrics: dict[str, float] = {}
                for mk, total_v in tok_metric_sums.items():
                    w = tok_metric_weights.get(mk, 0.0)
                    if w > 0.0:
                        step_metrics[mk] = total_v / w
                for mk, total_v in seq_metric_sums.items():
                    w = seq_metric_weights.get(mk, 0.0)
                    if w > 0.0:
                        step_metrics[mk] = total_v / w
                step_metrics["loss"] = iter_loss
                step_metrics["num_tokens"] = float(self._tokens_seen)
                last_metrics = step_metrics

                log_row: dict[str, Any] = {
                    "loss": float(iter_loss),
                    "reward": float(reward_stats["reward_mean"]),
                    "reward_std": float(reward_stats["reward_std"]),
                    "num_tokens": int(self._tokens_seen),
                    "sequential/round": float(round_idx),
                    "learning_rate": float(self._get_learning_rate()),
                }
                for key in (
                    "kl",
                    "entropy",
                    "mismatch_kl",
                    "mean_ratio",
                    "is_clipped",
                    "is_masked",
                    "kl_sample_train",
                    "mismatch_mean",
                    "veto_seq_fraction",
                ):
                    if key in step_metrics:
                        log_key = key if key in ("kl", "entropy") else f"async/{key}"
                        log_row[log_key] = float(step_metrics[key])
                self.log(log_row)

                self.control = self.callback_handler.on_step_end(
                    self.args, self.state, self.control
                )

            if steps_done > 0:
                last_metrics["loss"] = round_loss_sum / float(steps_done)
            last_metrics["num_tokens"] = float(self._tokens_seen)
            return last_metrics, steps_done, round_loss_sum

        def train(
            self,
            resume_from_checkpoint: str | bool | None = None,
            trial: Any = None,
            ignore_keys_for_eval: list[str] | None = None,
            **kwargs: Any,
        ) -> TrainOutput:
            layer_stream_handle = _get_layer_stream_handle(self.model)
            prev_refuse_gen: bool | None = None
            if layer_stream_handle is not None and callable(
                getattr(layer_stream_handle, "set_refuse_generate", None)
            ):
                prev_refuse_gen = layer_stream_handle.set_refuse_generate(True)
            try:
                return self._train_impl(
                    resume_from_checkpoint=resume_from_checkpoint,
                    trial=trial,
                    ignore_keys_for_eval=ignore_keys_for_eval,
                    **kwargs,
                )
            finally:
                if (
                    prev_refuse_gen is not None
                    and layer_stream_handle is not None
                    and callable(getattr(layer_stream_handle, "set_refuse_generate", None))
                ):
                    layer_stream_handle.set_refuse_generate(prev_refuse_gen)

        def _train_impl(
            self,
            resume_from_checkpoint: str | bool | None = None,
            trial: Any = None,
            ignore_keys_for_eval: list[str] | None = None,
            **kwargs: Any,
        ) -> TrainOutput:
            cfg = self.sequential_config
            max_steps = max(1, int(getattr(self.args, "max_steps", 1) or 1))
            num_generations = max(2, int(getattr(self, "num_generations", 4) or 4))
            gen_batch = max(
                num_generations,
                int(
                    getattr(self.args, "generation_batch_size", None)
                    or (
                        int(getattr(self.args, "per_device_train_batch_size", 1) or 1)
                        * int(getattr(self.args, "gradient_accumulation_steps", 1) or 1)
                    )
                ),
            )
            prompts_per_round = max(1, gen_batch // num_generations)

            dataset = self.train_dataset
            if dataset is None or len(dataset) == 0:
                raise RuntimeError("SequentialGRPOTrainer requires a non-empty train_dataset.")
            n_rows = len(dataset)

            self.create_optimizer_and_scheduler(num_training_steps=max_steps)
            for attr in ("model", "optimizer", "lr_scheduler"):
                setattr(self.callback_handler, attr, getattr(self, attr))

            if getattr(self.args, "gradient_checkpointing", False) and hasattr(
                self.model, "gradient_checkpointing_enable"
            ):
                gc_kwargs = dict(getattr(self.args, "gradient_checkpointing_kwargs", None) or {})
                gc_kwargs.setdefault("use_reentrant", False)
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)

            unwrapped_model = self.accelerator.unwrap_model(self.model)
            is_vllm_backend = str(cfg.rollout_backend_kind or "vllm").strip().lower() == "vllm"
            effective_lora_rank = (
                _validate_sequential_lora_for_vllm(
                    unwrapped_model, fallback_rank=cfg.lora_r
                )
                if (is_vllm_backend and is_peft_model(unwrapped_model))
                else int(cfg.lora_r or 32)
            )

            device = _resolve_model_exec_device(unwrapped_model)
            gpu_index, gpu_uuid = resolve_physical_gpu_identity(
                device.index if device.type == "cuda" and device.index is not None else 0
            )
            work_dir = Path(self.args.output_dir) / "_sequential_work"
            work_dir.mkdir(parents=True, exist_ok=True)

            seed = int(getattr(self.args, "seed", 42) or 42)
            rng = random.Random(seed)
            order = list(range(n_rows))
            rng.shuffle(order)
            cursor = 0
            completed_rounds = 0
            round_history: list[dict[str, Any]] = []

            self.state.max_steps = max_steps
            self.state.global_step = 0
            self.state.epoch = 0.0
            self.state.num_train_epochs = 1

            if isinstance(resume_from_checkpoint, (str, Path)) and str(resume_from_checkpoint).strip():
                (
                    completed_rounds,
                    cursor,
                    order,
                    restored_rng,
                    round_history,
                ) = self._restore_from_checkpoint(
                    resume_from_checkpoint,
                    n_rows=n_rows,
                    device=device,
                )
                if restored_rng is not None:
                    rng = restored_rng
                logger.info(
                    "Resumed sequential GRPO from %s (completed_rounds=%d, global_step=%d, cursor=%d)",
                    resume_from_checkpoint,
                    completed_rounds,
                    self.state.global_step,
                    cursor,
                )

            self.control = self.callback_handler.on_train_begin(
                self.args, self.state, self.control
            )

            max_completion = int(getattr(self, "max_completion_length", 512) or 512)
            max_prompt = int(getattr(self.args, "max_prompt_length", 0) or 0)
            cfg_max_len = int(cfg.max_length or 0)
            max_model_len = int(
                cfg.vllm_max_model_len
                or max(
                    2048,
                    max_completion * 2 + 1024,
                    cfg_max_len,
                    max_prompt + max_completion,
                )
            )
            # Clamp max_model_len to the policy model's max_position_embeddings when available.
            if is_vllm_backend:
                max_model_len = _judge_max_model_len(cfg.base_model, max_model_len)

            rollout_backend = self._custom_rollout_backend or ManagedVLLMRolloutBackend(
                base_model=cfg.base_model,
                base_revision=cfg.base_revision,
                tokenizer=self.processing_class,
                work_dir=work_dir,
                gpu_index=gpu_index,
                gpu_uuid=gpu_uuid,
                max_model_len=max_model_len,
                gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
                vram_limit_gb=cfg.vram_limit_gb,
                max_num_seqs=cfg.vllm_max_num_seqs,
                max_lora_rank=effective_lora_rank,
                cudagraph_mode=cfg.cudagraph_mode,
                enforce_eager=cfg.enforce_eager,
                trust_remote_code=cfg.trust_remote_code,
                concurrency=cfg.rollout_concurrency,
                health_timeout_s=cfg.health_timeout_s,
            )

            judge_runner = self._custom_judge_runner
            if judge_runner is None and cfg.sequential_judge_model:
                judge_runner = SequentialJudgeRunner(
                    judge_model=cfg.sequential_judge_model,
                    judge_model_id=cfg.sequential_judge_model_id or cfg.sequential_judge_model,
                    policy_model=cfg.base_model,
                    policy_model_id=cfg.policy_model_id or cfg.base_model,
                    revision=cfg.sequential_judge_revision,
                    work_dir=work_dir,
                    gpu_index=gpu_index,
                    gpu_uuid=gpu_uuid,
                    gpu_memory_utilization=min(0.85, cfg.vllm_gpu_memory_utilization),
                    vram_limit_gb=cfg.vram_limit_gb,
                    max_model_len=max_model_len,
                    max_tokens=cfg.sequential_judge_max_tokens,
                    reasoning_effort=cfg.sequential_judge_reasoning_effort,
                    cudagraph_mode=cfg.cudagraph_mode,
                    enforce_eager=cfg.enforce_eager,
                    trust_remote_code=cfg.trust_remote_code,
                    concurrency=cfg.rollout_concurrency,
                )

            scale_rewards = str(getattr(self.args, "scale_rewards", "group") or "group")
            temperature = float(getattr(self, "temperature", 1.0) or 1.0)
            top_p = float(getattr(self, "top_p", 1.0) or 1.0)
            top_k = int(getattr(self, "top_k", 0) or 0)
            min_p = float(getattr(self, "min_p", 0.0) or 0.0)
            rep_penalty = float(getattr(self, "repetition_penalty", 1.0) or 1.0)

            t_start = time.perf_counter()
            loss_sum = 0.0
            steps_done_this_call = 0
            stopped_after_round: int | None = None

            while self.state.global_step < max_steps:
                if self.control.should_training_stop:
                    break
                if cfg.stop_after_round is not None and completed_rounds >= int(cfg.stop_after_round):
                    stopped_after_round = completed_rounds
                    break

                round_idx = completed_rounds + 1
                prev_step = int(self.state.global_step)
                t_round = time.perf_counter()
                round_dir = work_dir / f"round_{round_idx:04d}"
                round_dir.mkdir(parents=True, exist_ok=True)

                # Select prompts for this round deterministically from the shuffled order.
                requests: list[SequentialRolloutRequest] = []
                epoch_completed = False
                for _ in range(prompts_per_round):
                    if cursor >= n_rows:
                        rng.shuffle(order)
                        cursor = 0
                    row_idx = order[cursor]
                    cursor += 1
                    if cursor >= n_rows:
                        epoch_completed = True
                    row = dict(dataset[row_idx])
                    raw_prompt = row.get("prompt")
                    row_ctk = row.get("chat_template_kwargs")
                    enable_thinking = (
                        row_ctk.get("enable_thinking")
                        if isinstance(row_ctk, Mapping) and "enable_thinking" in row_ctk
                        else cfg.enable_thinking
                    )
                    prompt_ids = _tokenize_prompt(
                        self.processing_class,
                        raw_prompt,
                        enable_thinking=enable_thinking,
                    )
                    prompt_text = (
                        raw_prompt
                        if isinstance(raw_prompt, str)
                        else self.processing_class.decode(prompt_ids, skip_special_tokens=False)
                    )
                    requests.append(
                        SequentialRolloutRequest(
                            prompt_index=row_idx,
                            prompt_text=prompt_text,
                            prompt_token_ids=prompt_ids,
                            raw_prompt=raw_prompt,
                            row=row,
                            num_generations=num_generations,
                            max_tokens=max_completion,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            repetition_penalty=rep_penalty,
                        )
                    )

                # Step 1: Export policy weights/LoRA & pause trainer off GPU.
                policy_path, is_lora = self._export_policy_for_rollout(
                    round_dir, round_idx=round_idx
                )
                pause_state = pause_trainer_for_rollout(
                    self.model,
                    self.optimizer,
                    ref_model=getattr(self, "ref_model", None),
                    device=device,
                    pause_hook=self._pause_hook,
                    gpu_index=gpu_index,
                    gpu_uuid=gpu_uuid,
                )

                rollouts: list[SequentialRolloutResult] = []
                vram_after_vllm: dict[str, Any] = {}
                judge_result: SequentialJudgeResult | None = None
                gpu_verified_clear = False
                try:
                    # Step 2: Wrap BOTH server startup AND rollout generation inside ONE try/finally
                    # so startup crashes also tear down the entire process group and verify GPU clear.
                    try:
                        rollout_backend.start(
                            policy_path=policy_path,
                            is_lora=is_lora,
                            round_idx=round_idx,
                            baseline_used_gib=pause_state.vram_after_pause_gib,
                        )
                        rollouts = rollout_backend.generate_batch(requests)
                    finally:
                        vram_after_vllm = rollout_backend.stop()
                        gpu_verified_clear = _teardown_is_verified_clear(vram_after_vllm)

                    if not gpu_verified_clear:
                        raise RuntimeError(
                            "Sequential rollout backend teardown did not verify clean GPU "
                            f"VRAM/process release ({vram_after_vllm!r}); refusing to resume "
                            "trainer weights onto GPU."
                        )

                    # Step 3: Optional sequential non-same-family judge (after vLLM stops).
                    if judge_runner is not None:
                        gpu_verified_clear = False
                        try:
                            judge_result = judge_runner.grade_round(
                                rollouts,
                                round_idx=round_idx,
                                baseline_used_gib=pause_state.vram_after_pause_gib,
                            )
                        finally:
                            if judge_result is not None:
                                gpu_verified_clear = _teardown_is_verified_clear(
                                    judge_result.vram_after_stop
                                )
                            else:
                                gpu_verified_clear = bool(
                                    getattr(judge_runner, "_last_teardown_verified", False)
                                )
                        if not gpu_verified_clear:
                            raise RuntimeError(
                                "Sequential judge teardown did not verify clean GPU VRAM/process "
                                "release; refusing to resume trainer weights onto GPU."
                            )
                finally:
                    # Clean up obsolete transient LoRA exports once vLLM has stopped.
                    if is_lora:
                        _cleanup_transient_lora_dirs(work_dir)
                    # Step 4a: ONLY resume trainer weights onto GPU when teardown/VRAM clear succeeded.
                    if gpu_verified_clear:
                        resume_trainer_after_rollout(
                            self.model,
                            self.optimizer,
                            pause_state,
                            ref_model=getattr(self, "ref_model", None),
                            resume_hook=self._resume_hook,
                        )
                    else:
                        logger.error(
                            "Refusing to resume trainer weights onto GPU after round %d: "
                            "rollout/judge GPU teardown verification failed.",
                            round_idx,
                        )

                # Score rollouts & compute advantages (honoring group, batch, and none scaling,
                # and excluding unscored None/NaN trajectories from baselines and loss masks).
                grouped_rewards, reward_stats = self._score_rollouts(
                    rollouts, judge_result=judge_result, round_idx=round_idx
                )
                grouped_trajs: list[list[Trajectory]] = []
                for res, g_rewards in zip(rollouts, grouped_rewards, strict=True):
                    group_trajs: list[Trajectory] = []
                    for gen, rew in zip(res.generations, g_rewards, strict=True):
                        scored = rew is not None and math.isfinite(float(rew))
                        group_trajs.append(
                            Trajectory(
                                prompt_id=f"r{round_idx}_p{res.prompt_index}",
                                policy_version=round_idx - 1,
                                end_policy_version=round_idx - 1,
                                prompt_token_ids=list(gen.prompt_token_ids or res.prompt_token_ids),
                                completion_token_ids=list(gen.token_ids),
                                completion_logprobs=list(gen.logprobs),
                                loss_mask=[1] * len(gen.token_ids) if scored else [0] * len(gen.token_ids),
                                completion_text=str(gen.text),
                                reward=float(rew) if scored else float("nan"),
                                error=None if scored else "unscored",
                                finish_reason=str(gen.finish_reason or ""),
                            )
                        )
                    grouped_trajs.append(group_trajs)

                _compute_sequential_advantages(grouped_trajs, scale_rewards=scale_rewards)
                trajectories = [t for g in grouped_trajs for t in g]

                # Step 4b: Run off-policy IS GRPO update(s) on GPU (advancing global_step per
                # actual optimizer step and running full compute_loss + callback lifecycle).
                train_metrics, steps_in_round, round_loss_sum = self._run_off_policy_update(
                    trajectories,
                    device=device,
                    max_steps=max_steps,
                    round_idx=round_idx,
                    reward_stats=reward_stats,
                )

                if steps_in_round > 0:
                    completed_rounds = round_idx
                    steps_done_this_call += steps_in_round
                    loss_sum += round_loss_sum

                will_stop = (
                    cfg.stop_after_round is not None
                    and completed_rounds >= int(cfg.stop_after_round)
                )
                if will_stop:
                    stopped_after_round = completed_rounds

                round_rec: dict[str, Any] = {
                    "round": round_idx,
                    "global_step": int(self.state.global_step),
                    "optimizer_steps_in_round": int(steps_in_round),
                    "elapsed_s": round(time.perf_counter() - t_round, 2),
                    "prompts": len(requests),
                    "trajectories": len(trajectories),
                    "valid_trajectories": sum(1 for t in trajectories if t.ok),
                    "vram_after_pause_gib": pause_state.vram_after_pause_gib,
                    "vram_after_vllm_stop": vram_after_vllm,
                    "vram_after_judge_stop": (
                        judge_result.vram_after_stop if judge_result is not None else None
                    ),
                    "rollout_stats": (
                        dict(getattr(rollout_backend, "last_round_stats", {}))
                        if getattr(rollout_backend, "last_round_stats", None)
                        else None
                    ),
                    "reward": reward_stats,
                    "train": {k: round(float(v), 6) for k, v in train_metrics.items()},
                }
                round_history.append(round_rec)

                # Save atomic staged checkpoint honoring save_strategy / save_steps /
                # save_total_limit (ALWAYS saving on explicit --stop-after-round or final step).
                if steps_in_round > 0 and _should_save_sequential_checkpoint(
                    prev_step=prev_step,
                    cur_step=int(self.state.global_step),
                    max_steps=max_steps,
                    save_strategy=getattr(self.args, "save_strategy", "steps"),
                    save_steps=getattr(self.args, "save_steps", None),
                    will_stop=will_stop,
                    epoch_completed=epoch_completed,
                ):
                    round_rec["checkpoint"] = str(
                        Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
                    )
                    try:
                        ckpt_dir = self._save_round_checkpoint(
                            completed_rounds=completed_rounds,
                            cursor=cursor,
                            order=order,
                            rng=rng,
                            round_history=round_history,
                            stopped_after_round=stopped_after_round,
                            work_dir=work_dir,
                        )
                    except BaseException:
                        round_rec.pop("checkpoint", None)
                        raise
                    round_rec["checkpoint"] = str(ckpt_dir)
                    self.control = self.callback_handler.on_save(
                        self.args, self.state, self.control
                    )

                if will_stop:
                    logger.info(
                        "Sequential GRPO stopping cleanly after round %d (--stop-after-round %d).",
                        completed_rounds,
                        int(cfg.stop_after_round),
                    )
                    break

            runtime_s = max(1e-6, time.perf_counter() - t_start)
            avg_loss = loss_sum / float(max(1, steps_done_this_call))
            final_metrics = {
                "train_runtime": round(runtime_s, 4),
                "train_steps_per_second": round(steps_done_this_call / runtime_s, 4),
                "train_loss": avg_loss,
                "num_tokens": int(self._tokens_seen),
                "epoch": float(self.state.epoch or 0.0),
                "step": int(self.state.global_step),
            }
            self.state.log_history.append(dict(final_metrics))
            self.actuator_sequential = {
                "vllm_mode": "sequential" if is_vllm_backend else None,
                "rollout_backend": str(cfg.rollout_backend_kind or "vllm"),
                "cudagraph_mode": (
                    ("EAGER" if cfg.enforce_eager else cfg.cudagraph_mode)
                    if is_vllm_backend
                    else None
                ),
                "loss_type": cfg.loss_type,
                "completed_rounds": int(completed_rounds),
                "global_step": int(self.state.global_step),
                "stopped_after_round": stopped_after_round,
                "judge_model": cfg.sequential_judge_model_id or cfg.sequential_judge_model,
                "rounds": round_history,
            }
            self.control = self.callback_handler.on_train_end(
                self.args, self.state, self.control
            )
            return TrainOutput(
                global_step=int(self.state.global_step),
                training_loss=avg_loss,
                metrics=final_metrics,
            )

    _SEQUENTIAL_TRAINER_CLS_CACHE = SequentialGRPOTrainer
    return SequentialGRPOTrainer


def __getattr__(name: str) -> Any:
    if name == "SequentialGRPOTrainer":
        return get_sequential_grpo_trainer_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
