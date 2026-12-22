"""Canonical loopback vLLM OpenAI-server launcher, VRAM clamp, and lifecycle manager.

Pure stdlib at import time (zero ``torch``, ``transformers``, ``trl``, or ``vllm`` imports).
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.runtime._process import (
    ManagedServerHandle,
    assert_loopback_host,
    find_free_local_port,
    query_gpu_mem_bytes_nvidia_smi,
    server_health,
    spawn_managed_server,
    stop_managed_server,
    wait_http_health,
)

logger = logging.getLogger(__name__)
VLLM_DEFAULT_HOST = "127.0.0.1"
VLLM_SUPPORTED_MAX_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
MIN_SAFE_VLLM_UTIL = 0.05
MIN_SAFE_VLLM_BYTES = int(0.5 * (1024**3))
_GIB = float(1024**3)
_VALID_ENTRYPOINTS = frozenset({"openai_api", "cli_serve", "trl", "vllm_serve"})
VllmServerHandle = ManagedServerHandle

__all__ = [
    "MIN_SAFE_VLLM_BYTES",
    "MIN_SAFE_VLLM_UTIL",
    "VLLM_DEFAULT_HOST",
    "VLLM_SUPPORTED_MAX_LORA_RANKS",
    "VllmLoraConfig",
    "VllmServerConfig",
    "VllmServerHandle",
    "build_vllm_serve_cmd",
    "clamp_vllm_gpu_utilization",
    "find_free_local_port",
    "round_vllm_lora_rank",
    "start_vllm_server",
    "stop_vllm_server",
    "vllm_health",
    "wait_vllm_ready",
]


@dataclass(frozen=True)
class VllmLoraConfig:
    """LoRA serving options for a managed vLLM server."""

    enable: bool = True
    max_lora_rank: int = 32
    max_loras: int = 4
    lora_modules: tuple[str, ...] = ()
    allow_runtime_updating: bool = False


@dataclass(frozen=True)
class VllmServerConfig:
    """Structured launch specification for :func:`build_vllm_serve_cmd`."""

    model: str
    host: str = VLLM_DEFAULT_HOST
    port: int = 0
    entrypoint: str = "openai_api"
    python_exe: str | None = None
    revision: str | None = None
    served_model_name: str | None = None
    gpu_memory_utilization: float | None = None
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    quantization: str | None = None
    kv_cache_dtype: str | None = None
    enforce_eager: bool = False
    enable_sleep_mode: bool = False
    enable_prefix_caching: bool | None = None
    trust_remote_code: bool = False
    logprobs_mode: str | None = None
    max_logprobs: int | None = None
    cudagraph_mode: str | None = None
    seed: int | None = None
    tool_call_parser: str | None = None
    weight_transfer_backend: str | None = None
    lora: VllmLoraConfig | None = None
    extra_args: tuple[str, ...] = ()
    cuda_visible_devices: str | None = None
    env: Mapping[str, str] | None = None


def round_vllm_lora_rank(rank: int | None, *, default: int = 64) -> int:
    """Return the smallest vLLM-supported ``--max-lora-rank`` covering ``rank``."""
    raw = default if rank is None else int(rank)
    if raw < 1:
        raise ActuatorRefusal(
            f"Adapter rank must be >= 1 for vLLM serving (got {raw}).",
            code="compat_conflict",
            facts={
                "adapter_rank": raw,
                "supported_max_lora_ranks": list(VLLM_SUPPORTED_MAX_LORA_RANKS),
            },
        )
    for cap in VLLM_SUPPORTED_MAX_LORA_RANKS:
        if cap >= raw:
            return cap
    raise ActuatorRefusal(
        (
            f"Adapter rank {raw} exceeds vLLM's maximum supported max_lora_rank ("
            f"{VLLM_SUPPORTED_MAX_LORA_RANKS[-1]})."
        ),
        code="compat_conflict",
        facts={
            "adapter_rank": raw,
            "supported_max_lora_ranks": list(VLLM_SUPPORTED_MAX_LORA_RANKS),
        },
    )


def _probe_loaded_torch_gpu_mem() -> tuple[int, int] | None:
    torch_mod = sys.modules.get("torch")
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda is None:
        return None
    try:
        if cuda.is_available():
            free_b, total_b = cuda.mem_get_info(cuda.current_device())
            return int(free_b), int(total_b)
    except (RuntimeError, OSError, AttributeError) as exc:
        logger.debug("torch.cuda.mem_get_info probe failed: %s", exc)
    return None


def clamp_vllm_gpu_utilization(
    requested_util: float,
    *,
    vram_limit_gb: float | None = None,
    gpu_index: int = 0,
    gpu_uuid: str | None = None,
    gpu_memory_info: tuple[int, int] | None = None,
) -> float:
    """Clamp ``--gpu-memory-utilization`` strictly below live free VRAM and ``vram_limit_gb``."""
    from actuator.recipes.hardware import vram_limit_gib

    effective_limit = vram_limit_gib(vram_limit_gb)
    req_raw = float(requested_util)
    if not math.isfinite(req_raw) or req_raw <= 0.0:
        raise ActuatorRefusal(
            f"Invalid vllm_gpu_memory_utilization={requested_util!r}; must be finite in (0, 0.95].",
            code="incompatible",
            facts={"requested_util": requested_util},
        )
    req = min(0.95, req_raw)
    mem_info = (
        gpu_memory_info
        or _probe_loaded_torch_gpu_mem()
        or query_gpu_mem_bytes_nvidia_smi(gpu_index=gpu_index, gpu_uuid=gpu_uuid)
    )
    if mem_info is None:
        if effective_limit is not None:
            raise ActuatorRefusal(
                (
                    f"Cannot enforce vram_limit_gb={effective_limit} GiB for vLLM because "
                    "live GPU memory probes failed."
                ),
                code="insufficient_memory",
                facts={"requested_util": req, "vram_limit_gb": effective_limit},
            )
        if req < MIN_SAFE_VLLM_UTIL:
            raise ActuatorRefusal(
                (
                    f"Requested vllm_gpu_memory_utilization ({req:.4f}) is below safe minimum "
                    f"{MIN_SAFE_VLLM_UTIL:.2f}."
                ),
                code="insufficient_memory",
                facts={"requested_util": req, "vram_limit_gb": effective_limit},
            )
        return round(req, 4)

    free_b = int(mem_info[0])
    total_b = int(mem_info[1])
    if total_b <= 0:
        raise ActuatorRefusal(
            f"Reported total GPU memory is invalid ({total_b} bytes); cannot boot vLLM.",
            code="insufficient_memory",
            facts={"free_bytes": free_b, "total_bytes": total_b},
        )
    used_b = max(0, total_b - free_b)
    usable_b = free_b - min(int(0.04 * total_b), int(1.0 * _GIB))
    if effective_limit is not None:
        usable_b = min(
            usable_b,
            int(float(effective_limit) * _GIB) - used_b - min(int(0.02 * total_b), int(0.5 * _GIB)),
        )
    computed_cap = usable_b / float(total_b)
    if usable_b < MIN_SAFE_VLLM_BYTES or computed_cap < MIN_SAFE_VLLM_UTIL:
        raise ActuatorRefusal(
            (
                f"Insufficient GPU VRAM headroom to boot vLLM safely (free={free_b / _GIB:.2f}"
                f" GiB, used={used_b / _GIB:.2f} GiB, total={total_b / _GIB:.2f} GiB, "
                f"vram_limit_gb={effective_limit}, computed_cap={max(0.0, computed_cap):.4f} "
                f"< {MIN_SAFE_VLLM_UTIL:.2f})."
            ),
            code="insufficient_memory",
            facts={
                "free_gib": round(free_b / _GIB, 3),
                "used_gib": round(used_b / _GIB, 3),
                "total_gib": round(total_b / _GIB, 3),
                "vram_limit_gb": effective_limit,
                "computed_cap": round(max(0.0, computed_cap), 4),
            },
        )
    effective_util = min(req, computed_cap)
    if effective_util < MIN_SAFE_VLLM_UTIL:
        raise ActuatorRefusal(
            (
                f"Effective vllm_gpu_memory_utilization ({effective_util:.4f}) is below safe "
                f"minimum {MIN_SAFE_VLLM_UTIL:.2f}."
            ),
            code="insufficient_memory",
            facts={
                "requested_util": req,
                "computed_cap": round(computed_cap, 4),
                "vram_limit_gb": effective_limit,
            },
        )
    return round(effective_util, 4)


def _coerce_lora_cfg(lora: VllmLoraConfig | Mapping[str, Any] | None) -> VllmLoraConfig | None:
    if lora is None or isinstance(lora, VllmLoraConfig):
        return lora
    raw_mods = lora.get("lora_modules") or ()
    mods = (str(raw_mods),) if isinstance(raw_mods, str) else tuple(str(m) for m in raw_mods)
    return VllmLoraConfig(
        enable=bool(lora.get("enable", True)),
        max_lora_rank=int(lora.get("max_lora_rank", 32)),
        max_loras=int(lora.get("max_loras", 4)),
        lora_modules=mods,
        allow_runtime_updating=bool(lora.get("allow_runtime_updating", False)),
    )


def _append_optional_vllm_flags(
    cmd: list[str], cfg: VllmServerConfig, env_out: dict[str, str]
) -> None:
    extra_flags = {str(a).split("=", 1)[0] for a in cfg.extra_args}
    for flag, val in (
        ("--revision", cfg.revision),
        ("--served-model-name", cfg.served_model_name),
        ("--logprobs-mode", cfg.logprobs_mode),
        ("--quantization", cfg.quantization),
    ):
        if val and flag not in extra_flags:
            cmd.extend([flag, str(val)])
    if cfg.gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(round(float(cfg.gpu_memory_utilization), 4))])
    if cfg.max_model_len is not None:
        cmd.extend(["--max-model-len", str(int(cfg.max_model_len))])
    if cfg.max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(int(cfg.max_num_seqs))])
    if cfg.kv_cache_dtype and str(cfg.kv_cache_dtype).strip().lower() != "auto":
        cmd.extend(["--kv-cache-dtype", str(cfg.kv_cache_dtype).strip().lower()])
    if cfg.enable_prefix_caching is not None:
        cmd.append(
            "--enable-prefix-caching" if cfg.enable_prefix_caching else "--no-enable-prefix-caching"
        )
    if cfg.seed is not None:
        cmd.extend(["--seed", str(int(cfg.seed))])
    if cfg.max_logprobs is not None:
        cmd.extend(["--max-logprobs", str(int(cfg.max_logprobs))])
    if cfg.enforce_eager:
        cmd.append("--enforce-eager")
    elif cfg.cudagraph_mode:
        cmd.extend(
            [
                "--compilation-config",
                json.dumps({"cudagraph_mode": str(cfg.cudagraph_mode).upper()}),
            ]
        )
    if cfg.enable_sleep_mode:
        cmd.append("--enable-sleep-mode")
        env_out["VLLM_SERVER_DEV_MODE"] = "1"
    if cfg.weight_transfer_backend:
        cmd.extend(
            ["--weight-transfer-config", json.dumps({"backend": str(cfg.weight_transfer_backend)})]
        )
        env_out["VLLM_SERVER_DEV_MODE"] = "1"
    if cfg.lora is not None and cfg.lora.enable:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(round_vllm_lora_rank(cfg.lora.max_lora_rank, default=32)),
                "--max-loras",
                str(max(1, int(cfg.lora.max_loras))),
            ]
        )
        if cfg.lora.lora_modules:
            cmd.extend(["--lora-modules", *cfg.lora.lora_modules])
        if cfg.lora.allow_runtime_updating:
            env_out["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    if cfg.tool_call_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", str(cfg.tool_call_parser)])
    if cfg.trust_remote_code:
        cmd.append("--trust-remote-code")
    cmd.extend(str(a) for a in cfg.extra_args)


def build_vllm_serve_cmd(
    model: str | VllmServerConfig,
    *,
    port: int = 0,
    entrypoint: str = "openai_api",
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    quantization: str | None = None,
    enforce_eager: bool = False,
    lora: VllmLoraConfig | Mapping[str, Any] | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], dict[str, str], str]:
    """Build a loopback-only vLLM server command, env overrides, and base URL."""
    cfg = (
        model
        if isinstance(model, VllmServerConfig)
        else VllmServerConfig(
            model=str(model),
            port=int(port),
            entrypoint=str(entrypoint),
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            quantization=quantization,
            enforce_eager=bool(enforce_eager),
            lora=_coerce_lora_cfg(lora),
            extra_args=tuple(str(a) for a in extra_args),
        )
    )
    if cfg.entrypoint not in _VALID_ENTRYPOINTS:
        raise ActuatorRefusal(
            (
                f"Unsupported vLLM entrypoint {cfg.entrypoint!r}; expected one of "
                f"{sorted(_VALID_ENTRYPOINTS)}."
            ),
            code="compat_conflict",
            facts={"entrypoint": cfg.entrypoint},
        )
    bind_host = assert_loopback_host(cfg.host, label="vLLM server")
    exe = str(cfg.python_exe or sys.executable)
    resolved_port = (
        int(cfg.port)
        if int(cfg.port) > 0
        else (0 if cfg.entrypoint == "vllm_serve" else find_free_local_port(bind_host))
    )

    if cfg.entrypoint == "openai_api":
        cmd = [
            exe,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            cfg.model,
            "--host",
            bind_host,
            "--port",
            str(resolved_port),
        ]
    elif cfg.entrypoint == "cli_serve":
        cmd = [
            exe,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            cfg.model,
            "--host",
            bind_host,
            "--port",
            str(resolved_port),
        ]
    elif cfg.entrypoint == "trl":
        cmd = [
            "trl",
            "vllm-serve",
            "--model",
            cfg.model,
            "--host",
            bind_host,
            "--port",
            str(resolved_port),
        ]
    else:
        cmd = ["vllm", "serve", cfg.model] + (
            ["--host", bind_host, "--port", str(resolved_port)] if resolved_port > 0 else []
        )

    env_out: dict[str, str] = (
        {"CUDA_VISIBLE_DEVICES": str(cfg.cuda_visible_devices)}
        if cfg.cuda_visible_devices is not None
        else {}
    )
    _append_optional_vllm_flags(cmd, cfg, env_out)
    if cfg.env:
        env_out.update({str(k): str(v) for k, v in cfg.env.items()})
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return cmd, env_out, f"http://{url_host}:{resolved_port or 8000}"


def start_vllm_server(
    cmd: Sequence[str],
    *,
    port: int,
    host: str = VLLM_DEFAULT_HOST,
    env: Mapping[str, str] | None = None,
    cuda_visible_devices: str | None = None,
    cwd: Path | None = None,
    log_path: Path | None = None,
    start_new_session: bool = True,
) -> VllmServerHandle:
    """Launch a loopback vLLM subprocess in its own process group and return its handle."""
    child_env = dict(os.environ)
    if sys.prefix != sys.base_prefix:
        child_env.setdefault("VIRTUAL_ENV", sys.prefix)
    venv_bin = str(Path(os.path.abspath(sys.executable)).parent)
    cur_path = child_env.get("PATH", "")
    if venv_bin not in cur_path.split(os.pathsep):
        child_env["PATH"] = f"{venv_bin}{os.pathsep}{cur_path}" if cur_path else venv_bin
    if not child_env.get("CUDA_HOME") and (Path("/usr/local/cuda") / "bin" / "nvcc").is_file():
        child_env["CUDA_HOME"] = "/usr/local/cuda"
        child_env["PATH"] = f"/usr/local/cuda/bin:{child_env['PATH']}"
    if cuda_visible_devices is not None:
        child_env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if env:
        child_env.update({str(k): str(v) for k, v in env.items()})
    return spawn_managed_server(
        cmd,
        port=port,
        host=host,
        env=child_env,
        cwd=cwd,
        log_path=log_path,
        start_new_session=start_new_session,
        label="vLLM server",
    )


def wait_vllm_ready(
    handle: VllmServerHandle, *, timeout_s: float = 600.0, poll_interval_s: float = 0.5
) -> float:
    """Wait until ``handle`` answers ``GET /health`` with HTTP 200; return elapsed seconds."""
    boot_s = wait_http_health(
        handle.proc,
        f"{handle.base_url}/health",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        request_timeout_s=5.0,
        log_path=handle.log_path,
        label="vLLM server",
    )
    handle.startup_s = round(boot_s, 3)
    return boot_s


def stop_vllm_server(
    handle: VllmServerHandle,
    *,
    grace_s: float = 25.0,
    verify_vram: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Terminate ``handle``'s process group cleanly and run optional VRAM release verification."""
    return stop_managed_server(handle, grace_s=grace_s, verify_vram=verify_vram)


def vllm_health(base_url: str, *, timeout_s: float = 5.0) -> bool:
    """Return True if a loopback vLLM server answers ``GET /health`` with HTTP 200."""
    return server_health(base_url, timeout_s=timeout_s)
