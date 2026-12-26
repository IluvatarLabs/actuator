"""Canonical vLLM server launcher, lifecycle manager, and HTTP control client."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.parse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.http import PinnedHTTPClient, raise_http_refusal
from actuator.runtime import _process as _proc
from actuator.runtime._process import (
    SERVER_ENV,
    find_free_local_port as find_free_local_port,
    show_tail as show_tail,
    visible_gpus,
)

VLLM_DEFAULT_HOST = "127.0.0.1"
VLLM_PORT = 8000
VLLM_SUPPORTED_MAX_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
START_SECONDS = 600.0
_LEAST_SHARE = 0.05
_GIB = 1024**3
_JIT_JOB_BYTES = 6 * _GIB
_SHARE_ENV = "ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION"
_SHARED_BUDGET = 0.85
_ENTRYPOINTS = {
    "openai_api": ("-m", "vllm.entrypoints.openai.api_server", "--model"),
    "cli_serve": ("-m", "vllm.entrypoints.cli.main", "serve"),
    "vllm_serve": ("vllm", "serve"),
}
_TOOL_PARSERS = (
    (("<function=", "<parameter=", "<tool_call>"), "qwen3_xml"),
    (("<function=", "<parameter="), "qwen3_coder"),
    (("<tool_call>", "</tool_call>"), "hermes"),
    (("<|python_tag|>",), "llama3_json"),
    (("[TOOL_CALLS]",), "mistral"),
    (("<\uff5ctool\u2581calls\u2581begin\uff5c>",), "deepseek_v3"),
)
_NO_ROOM = re.compile(
    r"Free memory on device \S+ \((?P<free>[\d.]+)/(?P<total>[\d.]+) GiB\) on startup is less than "
    r"desired GPU memory utilization \([\d.]+, (?P<need>[\d.]+) GiB\)"
    r"|(?P<cache>[\d.]+) GiB KV cache is needed, which is larger than"
    r"|No available memory for the cache blocks|CUDA out of memory"
)
_TRANSIENT_PROFILE = re.compile(r"Error in memory profiling", re.IGNORECASE)
_CUDA_MISMATCH = re.compile(r"CUDA compiler and CUDA toolkit headers are incompatible", re.I)
_JIT_NOTICE = re.compile(
    r"flashinfer.*(?:compil|build|ninja|jit)|(?:compil|build).*flashinfer", re.I
)
_CUDA_VER_DEFINE = re.compile(r"#\s*define\s+CUDA(?:RT)?_VERSION\s+(\d+)")
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+)\.(\d+)")
_NON_FLAGS = frozenset(
    (
        "model",
        "host",
        "port",
        "entrypoint",
        "python_exe",
        "cudagraph_mode",
        "weight_transfer_backend",
        "lora",
        "extra_args",
        "cuda_visible_devices",
        "env",
    )
)

VllmServerHandle = _proc.ManagedServerHandle
vllm_health = functools.partial(_proc.server_health, timeout_s=5.0)
stop_vllm_server = functools.partial(_proc.stop_managed_server, grace_s=25.0)


class NoRoom(ActuatorRefusal, RuntimeError):
    """A GPU has too little free memory for a vLLM server."""


class LoggedRefusal(ActuatorRefusal):
    """A refusal printed under a run's log tail so the run folder and log are kept."""


@dataclass(frozen=True)
class VllmLoraConfig:
    enable: bool = True
    max_lora_rank: int = 32
    max_loras: int = 4
    lora_modules: tuple[str, ...] = ()
    allow_runtime_updating: bool = False


@dataclass(frozen=True)
class VllmServerConfig:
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
    kv_cache_memory_bytes: int | None = None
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
    extra_args: Sequence[str] = ()
    cuda_visible_devices: str | None = None
    env: Mapping[str, str] | None = None


def round_vllm_lora_rank(
    rank: int | None, *, default: int = 64, min_rank: int = 1, clamp_max: bool = False
) -> int:
    ranks = VLLM_SUPPORTED_MAX_LORA_RANKS
    asked = default if rank is None else rank
    if not isinstance(asked, bool) and int(asked) >= 1:
        needed = max(min_rank, int(asked))
        fitting = [cap for cap in ranks if cap >= needed] or ([ranks[-1]] if clamp_max else [])
        if fitting:
            return fitting[0]
        said = f"Adapter rank {asked} exceeds vLLM max_lora_rank ({ranks[-1]})."
    else:
        said = f"Adapter rank must be an integer >= 1 for vLLM serving (got {rank!r})."
    raise ActuatorRefusal(
        said,
        code="compat_conflict",
        facts={"adapter_rank": rank, "supported_max_lora_ranks": list(ranks)},
    )


def vllm_max_jobs(
    env: Mapping[str, str] | None = None,
    *,
    free_ram_bytes: int | None = None,
    cpu_count: int | None = None,
) -> str:
    """Safe ``MAX_JOBS`` for FlashInfer JIT (~6 GiB/job), preserving user ``MAX_JOBS``."""
    preset = str((env or {}).get("MAX_JOBS") or os.environ.get("MAX_JOBS") or "").strip()
    if preset:
        return preset
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    ram = free_ram_bytes
    if ram is None:
        with contextlib.suppress(OSError, ValueError):
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemAvailable:"):
                    ram = int(ln.split()[1]) * 1024
                    break
        if ram is None:
            from actuator.recipes import hardware

            ram = hardware.host_memory()
    if not ram or ram <= 0:
        return str(min(2, cpus))
    return str(max(1, min(cpus, int(ram // _JIT_JOB_BYTES))))


def _cuda_ver(path: Path, is_nvcc: bool = False) -> tuple[int, int] | None:
    if is_nvcc:
        if not path.is_file():
            return None
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            out = subprocess.check_output(
                [str(path), "--version"], stderr=subprocess.STDOUT, text=True, timeout=10.0
            )
            m = _NVCC_RELEASE_RE.search(out)
            return (int(m[1]), int(m[2])) if m else None
        return None
    for name in ("cuda_runtime_api.h", "cuda.h"):
        with contextlib.suppress(OSError):
            if (path / name).is_file():
                m = _CUDA_VER_DEFINE.search((path / name).read_text("utf-8", errors="replace"))
                if m:
                    return (int(m[1]) // 1000, (int(m[1]) % 1000) // 10)
    return None


def _check_cuda_headers(nvcc: Path, system_include: Path) -> None:
    nvcc_v = _cuda_ver(nvcc, True)
    sys_v = _cuda_ver(system_include)
    if nvcc_v and sys_v and nvcc_v != sys_v:
        raise ActuatorRefusal(
            f"CUDA compiler ({nvcc}, CUDA {nvcc_v[0]}.{nvcc_v[1]}) does not match system headers "
            f"in {system_include} (CUDA {sys_v[0]}.{sys_v[1]}), and no matching CUDA include "
            "directory was found. Install matching CUDA headers or set CUDA_HOME to a complete toolkit.",
            code="refused",
            facts={"nvcc": str(nvcc), "nvcc_cuda": list(nvcc_v), "sys_cuda": list(sys_v)},
        )


def cuda_compiler_env(
    env: Mapping[str, str] | None = None,
    *,
    site_dirs: Sequence[Path] | None = None,
    system_include: Path = Path("/usr/include"),
) -> dict[str, str]:
    """Assemble PATH/CUDA_HOME/CPATH/MAX_JOBS so FlashInfer matches nvcc to its CUDA headers."""
    merged = os.environ | dict(env or {})
    uv_dirs = (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin")
    paths = list(
        dict.fromkeys(
            [
                str(Path(sys.executable).resolve().parent),
                *(p for p in merged.get("PATH", "").split(os.pathsep) if p),
                *(str(d) for d in uv_dirs if (d / "uv").is_file()),
            ]
        )
    )
    extra: dict[str, str] = {"MAX_JOBS": vllm_max_jobs(merged)}
    if sys.prefix != sys.base_prefix:
        extra["VIRTUAL_ENV"] = merged.get("VIRTUAL_ENV", sys.prefix)
    if site_dirs is None:
        raw = sysconfig.get_paths()
        site_dirs = list(dict.fromkeys(Path(raw[k]) for k in ("platlib", "purelib") if k in raw))
    site_inc = [
        p for r in site_dirs for p in sorted((r / "nvidia").glob("*/include")) if p.is_dir()
    ]
    nvccs = [
        p.parents[1]
        for r in site_dirs
        for p in sorted((r / "nvidia").glob("*/bin/nvcc"))
        if p.is_file()
    ]
    venv_cuda = nvccs[0] if nvccs else None
    cuda_home = merged.get("CUDA_HOME", "").strip()
    if not cuda_home:
        sys_roots = [
            Path("/usr/local/cuda"),
            *sorted(Path("/usr/local").glob("cuda-*"), reverse=True),
        ]
        cands = [
            r for r in dict.fromkeys([*nvccs[:1], *sys_roots]) if (r / "bin" / "nvcc").is_file()
        ]
        picked = next(
            (
                c
                for c in cands
                if _cuda_ver(c / "bin" / "nvcc", True) in {_cuda_ver(c / "include")} - {None}
            ),
            cands[0] if cands else None,
        )
        if picked is not None:
            cuda_home = str(picked)
            extra["CUDA_HOME"] = cuda_home
    nvcc_v = _cuda_ver(Path(cuda_home) / "bin" / "nvcc", True) if cuda_home else None
    home_inc = Path(cuda_home) / "include" if cuda_home else None
    complete = bool(home_inc and nvcc_v and _cuda_ver(home_inc) == nvcc_v)
    includes = (
        []
        if complete and (venv_cuda is None or Path(cuda_home) != venv_cuda)
        else [p for p in site_inc if nvcc_v is None or _cuda_ver(p) in (None, nvcc_v)]
    )
    if cuda_home:
        home_bin = os.path.join(cuda_home, "bin")
        if os.path.isdir(home_bin) and home_bin not in paths:
            paths.insert(0, home_bin)
        if home_inc and home_inc.is_dir() and not complete and home_inc not in includes:
            includes.insert(0, home_inc)
    if includes:
        existing = [p for p in merged.get("CPATH", "").split(os.pathsep) if p]
        extra["CPATH"] = os.pathsep.join(dict.fromkeys([*(str(p) for p in includes), *existing]))
    elif cuda_home and not complete:
        _check_cuda_headers(Path(cuda_home) / "bin" / "nvcc", system_include)
    extra["PATH"] = os.pathsep.join(paths)
    return extra


def clamp_vllm_gpu_utilization(
    requested_util: float,
    *,
    vram_limit_gb: float | None = None,
    gpu_uuid: str | None = None,
) -> float:
    from actuator.recipes.hardware import vram_limit_gib

    asked = float(requested_util)
    if not math.isfinite(asked) or asked <= 0:
        raise ActuatorRefusal(
            f"Invalid vllm_gpu_memory_utilization={requested_util!r}; must be finite in (0, 0.95].",
            code="incompatible",
            facts={"requested_util": requested_util},
        )
    limit = vram_limit_gib(vram_limit_gb)
    share = min(0.95, asked)
    facts: dict[str, Any] = {"requested_util": share, "vram_limit_gb": limit}
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    memory: tuple[int, int] | None = None
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        if cuda is not None and cuda.is_available():
            free_b, total_b = cuda.mem_get_info(cuda.current_device())
            memory = (int(free_b), int(total_b))
    memory = memory or _proc.query_gpu_mem_bytes_nvidia_smi(gpu_uuid)
    if memory is None and limit is not None:
        raise ActuatorRefusal(
            f"Cannot enforce vram_limit_gb={limit} GiB for vLLM: live GPU probes failed.",
            code="insufficient_memory",
            facts=facts,
        )
    if memory is not None:
        free, total = memory
        if total <= 0:
            raise ActuatorRefusal(
                f"Reported total GPU memory is invalid ({total} bytes); cannot boot vLLM.",
                code="insufficient_memory",
                facts=facts,
            )
        used = max(0, total - free)
        usable = free - min(int(0.04 * total), _GIB)
        if limit is not None:
            usable = min(usable, int(limit * _GIB) - used - min(int(0.02 * total), _GIB // 2))
        cap = usable / total
        if usable < _GIB // 2 or cap < _LEAST_SHARE:
            sizes = {"free": free / _GIB, "used": used / _GIB, "total": total / _GIB}
            told = ", ".join(f"{k}={v:.2f} GiB" for k, v in sizes.items())
            raise ActuatorRefusal(
                f"Insufficient GPU VRAM headroom to boot vLLM safely "
                f"({told}, vram_limit_gb={limit}, computed_cap={max(0.0, cap):.4f}).",
                code="insufficient_memory",
                facts=facts | {f"{k}_gib": round(v, 3) for k, v in sizes.items()},
            )
        share = min(share, cap)
    if share < _LEAST_SHARE:
        raise ActuatorRefusal(
            f"vllm_gpu_memory_utilization ({share:.4f}) is below {_LEAST_SHARE:.2f}.",
            code="insufficient_memory",
            facts=facts,
        )
    return round(share, 4)


def wait_vllm_ready(
    server: VllmServerHandle, *, timeout_s: float = START_SECONDS, poll_interval_s: float = 0.5
) -> float:
    noticed = False

    def check_jit() -> None:
        nonlocal noticed
        if noticed or server.log_path is None:
            return
        if _JIT_NOTICE.search(
            _proc.tail_log_file(server.log_path, lines=30, since=server.log_start)
        ):
            noticed = True
            print(
                "Compiling GPU kernels for vLLM (first run can take a few minutes) ...", flush=True
            )

    try:
        return _proc.wait_managed_ready(
            server,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            request_timeout_s=5.0,
            on_poll=check_jit,
        )
    except RuntimeError:
        log = _proc.tail_log_file(server.log_path, lines=400, since=server.log_start)
        if _CUDA_MISMATCH.search(log):
            raise ActuatorRefusal(
                "FlashInfer could not compile vLLM kernels because the CUDA compiler and system "
                "CUDA toolkit headers are incompatible. Set CUDA_HOME to a toolkit whose headers "
                "match nvcc (or remove mismatched system CUDA headers) and run again.",
                code="refused",
                facts={"variable": "CUDA_HOME"},
            ) from None
        said = _NO_ROOM.search(log)
        if said is None:
            raise
    gib = {k: float(v) for k, v in said.groupdict().items() if v}
    index, *now = _proc.nvidia_card(server.card) or (server.card or "0",)
    if "free" not in gib and now:
        gib |= {"free": now[0] / _GIB, "total": now[1] / _GIB}
    card = f"GPU {index}".replace("GPU GPU-", "GPU-")
    free = (
        f"{gib['free']:.1f} of its {gib['total']:.1f} GiB free"
        if "free" in gib
        else "too little memory free"
    )
    if "cache" in gib:
        needs = f"and the KV cache alone needs {gib['cache']:.1f} GiB"
    elif "need" in gib:
        needs = f"and vLLM was given {gib['need']:.1f} GiB to take"
    else:
        needs = "too little for the model and its KV cache"
    lower = "vllm_gpu_memory_utilization" if "need" in gib else "vllm_max_model_length"
    raise NoRoom(
        f"The vLLM server could not start: {card} has {free}, {needs}. Close what else uses that "
        f"GPU (nvidia-smi lists it), lower {lower}, or choose a smaller model.",
        code="out_of_memory",
        facts={"device": "cuda", "gpu": card, **{f"{k}_gib": v for k, v in gib.items()}},
        remedies=({"choose": "model"},),
    )


def build_vllm_serve_cmd(
    model: str | VllmServerConfig, **options: Any
) -> tuple[list[str], dict[str, str], str]:
    cfg = model if isinstance(model, VllmServerConfig) else VllmServerConfig(model, **options)
    if cfg.entrypoint not in _ENTRYPOINTS:
        raise ActuatorRefusal(
            f"Unsupported vLLM entrypoint {cfg.entrypoint!r}; expected {sorted(_ENTRYPOINTS)}.",
            code="compat_conflict",
            facts={"entrypoint": cfg.entrypoint},
        )
    host = _proc.assert_loopback_host(cfg.host, label="vLLM server")
    shown = cfg.entrypoint == "vllm_serve"
    port = cfg.port or (0 if shown else find_free_local_port(host))
    named = {
        f.name: getattr(cfg, f.name)
        for f in fields(cfg)
        if f.name not in _NON_FLAGS and getattr(cfg, f.name) != f.default
    }
    if cfg.cudagraph_mode and not cfg.enforce_eager:
        named["compilation_config"] = json.dumps({"cudagraph_mode": cfg.cudagraph_mode.upper()})
    if cfg.weight_transfer_backend:
        named["weight_transfer_config"] = json.dumps({"backend": cfg.weight_transfer_backend})
    if cfg.lora is not None and cfg.lora.enable:
        named |= {
            "enable_lora": True,
            "max_lora_rank": round_vllm_lora_rank(cfg.lora.max_lora_rank, default=32),
            "max_loras": max(1, cfg.lora.max_loras),
            **({"lora_modules": cfg.lora.lora_modules} if cfg.lora.lora_modules else {}),
        }
    if cfg.tool_call_parser:
        named["enable_auto_tool_choice"] = True
    extra = [str(arg) for arg in cfg.extra_args]
    given = {arg.split("=", 1)[0] for arg in extra}
    flags: list[str] = []
    for name, value in named.items():
        flag = f"--{'no-' if value is False else ''}{name.replace('_', '-')}"
        if value in ("", "auto") or flag in given:
            continue
        val = round(value, 4) if isinstance(value, float) else value
        vals = val if isinstance(val, tuple) else (() if isinstance(val, bool) else (val,))
        flags += [flag, *map(str, vals)]
    cmd = ([] if shown else [str(cfg.python_exe or sys.executable)]) + [
        *_ENTRYPOINTS[cfg.entrypoint],
        cfg.model,
    ]
    if port:
        cmd += ["--host", host, "--port", str(port)]
    env: dict[str, str] = {}
    if cfg.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg.cuda_visible_devices)
    if cfg.enable_sleep_mode or cfg.weight_transfer_backend:
        env["VLLM_SERVER_DEV_MODE"] = "1"
    if cfg.lora is not None and cfg.lora.enable and cfg.lora.allow_runtime_updating:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return (
        cmd + flags + extra,
        env | {str(k): str(v) for k, v in (cfg.env or {}).items()},
        _proc.local_url(host, port or 8000),
    )


def start_vllm_server(
    cmd: Sequence[str], *, port: int, env: Mapping[str, str] | None = None, **where: Any
) -> VllmServerHandle:
    merged = cuda_compiler_env(env) | dict(env or {})
    needs_pkg = merged.get("VLLM_SERVER_DEV_MODE") == "1" or "--weight-transfer-config" in cmd
    has_pkg = (
        importlib.util.find_spec("pip")
        or shutil.which("uv", path=merged["PATH"])
        or shutil.which("pip", path=merged["PATH"])
    )
    if needs_pkg and not has_pkg:
        raise ActuatorRefusal(
            "The vLLM server needs `pip` or `uv` available in its environment to answer TRL's "
            "startup checks, and neither was found on PATH. Install `pip` into this environment "
            "or add `uv` to PATH, then run again.",
            code="engine_missing",
            facts={"missing": ["pip", "uv"]},
        )
    return _proc.spawn_managed_server(cmd, port=port, env=merged, label="vLLM server", **where)


class VllmControl:
    """Sleep, wake, and hot-swap LoRA adapters on a running vLLM server."""

    refused = ""

    def __init__(
        self, base_url: str, *, timeout: float = 60.0, headers: Mapping[str, str] | None = None
    ) -> None:
        cleaned = str(base_url or "").strip().rstrip("/").removesuffix("/v1").rstrip("/")
        parts = urllib.parse.urlsplit(cleaned)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"invalid vllm_base_url {base_url!r}; expected http(s):// URL")
        self.base_url = cleaned
        self.timeout = float(timeout)
        self.headers = dict(headers or {})

    def _send(self, method: str, path: str, body: Any = None, timeout: float | None = None) -> Any:
        client = PinnedHTTPClient(
            self.base_url,
            headers=self.headers,
            timeout=timeout or self.timeout,
            max_bytes=2_000_000,
            allow_loopback=True,
            allow_private_lan=True,
            allow_insecure_http=True,
            max_retries=0,
        )
        return client.request(
            method,
            path,
            json_body=body,
            body=b"" if body is None and method == "POST" else None,
            raise_for_status=False,
        )

    def _done(self, path: str, body: Any = None, timeout: float | None = None) -> bool:
        try:
            reply = self._send("POST", path, body, timeout)
            if 200 <= reply.status < 300:
                return True
            raise_http_refusal(reply)
        except (ActuatorRefusal, OSError) as exc:
            self.refused = str(exc)
            return False

    def sleep(self, level: int = 1) -> bool:
        return self._done(f"/sleep?level={int(level)}")

    def wake(self, *, reload_weights: bool = False) -> bool:
        return self._done("/wake_up") and (
            not reload_weights
            or self._done("/collective_rpc", {"method": "reload_weights"}, START_SECONDS)
        )

    def load_lora(self, name: str, path: str | Path) -> str:
        cleaned = str(name or "").strip()
        if not cleaned:
            raise ValueError("lora_name must be a non-empty string")
        folder = Path(path).expanduser().resolve()
        if not folder.is_dir():
            raise RuntimeError(f"LoRA adapter directory does not exist for {cleaned!r}: {folder}")
        body = {"lora_name": cleaned, "lora_path": str(folder), "load_inplace": False}
        route = "/v1/load_lora_adapter"
        try:
            reply = self._send("POST", route, body)
            if (
                reply.status == 400
                and "already" in reply.text().lower()
                and "loaded" in reply.text().lower()
            ):
                self.unload_lora(cleaned, timeout=min(30.0, self.timeout))
                reply = self._send("POST", route, body)
        except (ActuatorRefusal, OSError) as exc:
            raise RuntimeError(f"vLLM POST {route} for {cleaned!r} failed: {exc}") from exc
        if not 200 <= reply.status < 300:
            raise RuntimeError(
                f"vLLM POST {route} for {cleaned!r} failed with HTTP {reply.status}: {reply.text()[:400]}"
            )
        return cleaned

    def unload_lora(self, name: str, *, timeout: float | None = None) -> bool:
        cleaned = str(name or "").strip()
        return bool(cleaned) and self._done(
            "/v1/unload_lora_adapter", {"lora_name": cleaned}, timeout
        )

    def models(self) -> list[dict[str, Any]] | None:
        try:
            reply = self._send("GET", "/v1/models")
            found = reply.json().get("data") if 200 <= reply.status < 300 else None
        except (ActuatorRefusal, OSError, ValueError, AttributeError):
            return None
        return [e for e in found if isinstance(e, dict)] if isinstance(found, list) else None


def generates_with_vllm(recipe: Any) -> bool:
    kind = recipe.transform.kind
    plays = kind in ("grpo", "sdpo") or (
        kind == "distill" and recipe.trainer_settings.distill_on_policy
    )
    return kind == "mopd" or bool(plays and recipe.trainer_settings.use_vllm)


def own_teachers(recipe: Any) -> dict[str, str]:
    t = recipe.transform
    if t.teacher_server_urls:
        return {}
    return dict(t.teacher_models or ({"default": t.teacher_model} if t.teacher_model else {}))


def serves(recipe: Any) -> bool:
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    if not generates_with_vllm(recipe) or SERVER_ENV in os.environ:
        return False
    theirs = str(recipe.trainer_args.get("vllm_server_base_url") or "").strip()
    if recipe.transform.kind != "mopd":
        return not theirs and is_dedicated_vllm_server(
            recipe.trainer_settings.vllm_mode, use_vllm=True
        )
    if theirs and own_teachers(recipe):
        raise ActuatorRefusal(
            "trainer_args.vllm_server_base_url names a student server of your own, but no "
            "transform.teacher_server_urls names the teachers'. Give both, or leave the first "
            "out and Actuator starts them all. Nothing was run."
        )
    return not theirs


def sleeps_on_one_card(recipe: Any, cards: Sequence[Any], gpus: int) -> bool:
    if (
        not recipe.transform.harnesses
        or not generates_with_vllm(recipe)
        or recipe.trainer_args.get("vllm_server_base_url")
    ):
        return False
    mode = recipe.transform.execution_mode
    return mode == "sleep_wake_1gpu" if mode is not None else (gpus == 1 and len(cards) <= 1)


def _tool_parser(repo: str, revision: str | None, asked: Any, *, auto: bool) -> str | None:
    if asked is None and not auto:
        return None
    if asked not in (None, True):
        named = str(asked).strip()
        return None if named.lower() in ("", "none", "off", "false") else named
    from actuator.recipes.gguf_header import cached_file

    folder = Path(repo).expanduser()
    template = ""
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        with contextlib.suppress(OSError, ValueError, TypeError):
            found = folder / name if folder.is_dir() else cached_file(repo, name, revision)
            if found is None:
                continue
            text = found.read_text(encoding="utf-8")
            if name.endswith(".json"):
                text = json.dumps(json.loads(text).get("chat_template") or "", ensure_ascii=False)
            if text.strip(' "'):
                template = text
                break
    return next((n for marks, n in _TOOL_PARSERS if all(m in template for m in marks)), "hermes")


def _lora(rank: int, slots: int) -> VllmLoraConfig:
    return VllmLoraConfig(
        max_lora_rank=round_vllm_lora_rank(max(1, rank), min_rank=8, clamp_max=True),
        max_loras=max(1, slots),
        allow_runtime_updating=True,
    )


def _adapter_ranks(recipe: Any) -> list[int]:
    return [
        recipe.lora.r or 16,
        *(int(r) for r in ((recipe.lora_args or {}).get("rank_pattern") or {}).values()),
    ]


def _config(model: str, *, auto_parser: bool | None = None, **options: Any) -> VllmServerConfig:
    from actuator.recipes.schema import hub_source

    repo, revision = hub_source(model)
    if auto_parser is not None:
        options["tool_call_parser"] = _tool_parser(
            repo, revision, options.get("tool_call_parser"), auto=auto_parser
        )
    return VllmServerConfig(
        model=repo,
        revision=revision,
        entrypoint="cli_serve",
        logprobs_mode="processed_logprobs",
        max_logprobs=-1,
        **options,
    )


def server_config(recipe: Any, *, asleep: bool = False, **asked: Any) -> VllmServerConfig:
    from actuator.recipes.hardware import SERVER_VLLM_SHARE
    from actuator.recipes.schema import VLLM_ADAPTER_SLOTS, vllm_lora_rank

    args = recipe.trainer_args
    harnesses = recipe.transform.harnesses
    port_raw = (
        args.get("vllm_port") if args.get("vllm_port") is not None else args.get("vllm_server_port")
    )
    if port_raw is None and not harnesses:
        port = VLLM_PORT
    else:
        text = str(port_raw or "").strip().lower()
        if text in ("", "auto", "0"):
            port = find_free_local_port()
        elif text.isdigit() and int(text) <= 65535:
            port = int(text)
        else:
            raise ActuatorRefusal(
                f"trainer_args.vllm_port must be 0 to 65535, or 'auto', got {port_raw!r}. Nothing was run."
            )
    lora = None
    if "lora" not in asked and harnesses:
        ranks = [32, *(_adapter_ranks(recipe) if recipe.lora else [])]
        kept = (int(args.get("max_staleness") or 4) + 2) * len(harnesses)
        lora = _lora(
            int(args.get("max_lora_rank") or max(ranks)), int(args.get("max_loras") or max(6, kept))
        )
    elif "lora" not in asked and recipe.trainer_settings.vllm_sync == "adapter":
        lora = _lora(vllm_lora_rank(recipe.lora.r), VLLM_ADAPTER_SLOTS)
    rows = (recipe.trainer_settings.per_device_train_batch_size or 1) * 4
    own = {
        "port": port,
        "gpu_memory_utilization": args.get("vllm_gpu_memory_utilization") or SERVER_VLLM_SHARE,
        "max_model_len": int(args.get("vllm_max_model_length") or -1),
        "max_num_seqs": min(128, max(32, rows * int(args.get("num_generations") or 8))),
        "enable_sleep_mode": asleep,
        "weight_transfer_backend": None if harnesses else "nccl",
        "env": {"VLLM_SERVER_DEV_MODE": "1"},
        "lora": lora,
        "tool_call_parser": args.get("vllm_tool_call_parser"),
    }
    return _config(
        recipe.model,
        auto_parser=None if "tool_call_parser" in asked else bool(harnesses),
        **(own | asked),
    )


@contextlib.contextmanager
def mopd_servers(
    recipe: Any, cards: Sequence[tuple[str, int | None]], gpus: int, log: Path
) -> Iterator[tuple[str, dict[str, str]]]:
    from actuator.doors.adapters import inspect_adapter
    from actuator.recipes.hardware import SERVER_VLLM_SHARE

    asked_len = recipe.trainer_args.get("vllm_max_model_length")
    length = (
        max(64, int(asked_len))
        if asked_len
        else max(4096, (recipe.trainer_settings.max_length or 1024) * 2)
    )
    urls = dict(recipe.transform.teacher_server_urls or {})
    for url in urls.values():
        teacher = VllmControl(url, timeout=5.0)
        models = teacher.models()
        if not models:
            raise ActuatorRefusal(
                f"The MOPD teacher server {teacher.base_url} did not answer /v1/models with the model "
                "it serves. Start it with vLLM, or leave out transform.teacher_server_urls so Actuator "
                "starts the teachers itself. Nothing was trained."
            )
        t_len = min(int(m.get("max_model_len") or 0) for m in models)
        if t_len <= length:
            raise ActuatorRefusal(
                f"The MOPD teacher server {teacher.base_url} reads {t_len} tokens (max_model_len), "
                f"which must be more than the student's {length}. "
                f"Start it with --max-model-len {length + 16} or higher. Nothing was trained."
            )
    teachers = own_teachers(recipe)
    student_card, *others = [c for c, _ in cards[gpus:]]
    pool = others or [student_card]
    placed = {
        None: student_card,
        **{n: pool[i % len(pool)] for i, n in enumerate(sorted(teachers))},
    }
    util = float(recipe.trainer_args.get("vllm_gpu_memory_utilization") or SERVER_VLLM_SHARE)
    shares = {
        c: round(util if n == 1 else min(util, _SHARED_BUDGET / n), 3)
        for c, n in Counter(placed.values()).items()
    }
    base = {
        "port": find_free_local_port(),
        "gpu_memory_utilization": shares[student_card],
        "max_model_len": length,
        "tool_call_parser": None,
    }
    if recipe.lora is None or recipe.trainer_settings.vllm_sync == "merged":
        student_cfg = server_config(recipe, **base, lora=None, weight_transfer_backend="nccl")
    else:
        ranks = _adapter_ranks(recipe)
        merged = recipe.transform.uni_mopd_init_adapters
        if merged:
            ranks.append(
                (recipe.transform.uni_mopd_target_rank or 0)
                if (recipe.transform.uni_mopd_merge_method or "svd") == "svd"
                else sum(inspect_adapter(Path(p).expanduser()).r for p in merged)
            )
        if max(ranks) > VLLM_SUPPORTED_MAX_LORA_RANKS[-1]:
            cap = VLLM_SUPPORTED_MAX_LORA_RANKS[-1]
            raise ActuatorRefusal(
                f"The student's LoRA rank ({max(ranks)}) exceeds the {cap} vLLM can serve. "
                "Lower lora.r, rank_pattern or uni_mopd_target_rank, or set "
                "training.vllm_sync: merged. Nothing was run."
            )
        slots = max(6, int(recipe.trainer_args.get("max_staleness") or 4) + 2)
        student_cfg = server_config(
            recipe, **base, weight_transfer_backend=None, lora=_lora(max(ranks), slots)
        )
    with contextlib.ExitStack() as servers:
        for name in sorted(teachers):
            card = placed[name]
            cfg = _config(
                teachers[name],
                max_model_len=length + 16,
                port=find_free_local_port(),
                gpu_memory_utilization=shares[card],
            )
            urls[name] = servers.enter_context(
                running(cfg, card, f"MOPD teacher ({name}) vLLM server", log=log)
            )
        yield (
            servers.enter_context(
                running(student_cfg, student_card, "MOPD student vLLM server", log=log)
            ),
            urls,
        )


def refuse_taken(url: str) -> None:
    if vllm_health(url):
        raise ActuatorRefusal(
            f"A server already answers at {url}, where the vLLM server this run starts listens. "
            "Stop it (an earlier run's, or one started by hand) and run again. Nothing was trained."
        )


def _should_retry_vllm_startup(
    log_path: Path, log_start: int, exc: Exception, card: str | None
) -> bool:
    if _TRANSIENT_PROFILE.search(_proc.tail_log_file(log_path, lines=200, since=log_start)):
        return True
    if not isinstance(exc, NoRoom):
        return False
    before = _proc.nvidia_card(card)
    if before is None:
        return False
    time.sleep(2.0)
    after = _proc.nvidia_card(card)
    return after is not None and after[1] > before[1] + 256 * 1024**2


@contextlib.contextmanager
def running(
    config: VllmServerConfig,
    card: str,
    what: str = "vLLM server that writes the model's answers",
    *,
    asleep: bool = False,
    where: str = "a GPU beside the trainer's",
    log: Path | None = None,
    retry_delay_s: float = 5.0,
) -> Iterator[str]:
    command, env, url = build_vllm_serve_cmd(config)
    refuse_taken(url)
    place = "this GPU, in turns with the trainer" if asleep else where
    print(f"Starting the {what} on {place}; it loads {config.model} first.", flush=True)
    with contextlib.ExitStack() as stack:
        output = log
        if output is None:
            output = Path(tempfile.mkdtemp(prefix="actuator-vllm-")) / "server.log"
            stack.callback(shutil.rmtree, output.parent, ignore_errors=True)
        server: VllmServerHandle | None = None
        for attempt in range(2):
            server = start_vllm_server(
                command, port=config.port, env=env, cuda_visible_devices=card, log_path=output
            )
            try:
                wait_vllm_ready(server, timeout_s=math.inf, poll_interval_s=2)
                break
            except RuntimeError as exc:
                stop_vllm_server(server, grace_s=10.0)
                if attempt == 0 and _should_retry_vllm_startup(output, server.log_start, exc, card):
                    print(
                        f"The {what} hit a transient GPU memory profiling error at startup; "
                        f"retrying once in {retry_delay_s:g}s ...",
                        flush=True,
                    )
                    time.sleep(retry_delay_s)
                    continue
                stack.pop_all()
                show_tail(output, server.log_start)
                if isinstance(exc, ActuatorRefusal):
                    said = exc
                else:
                    code = server.proc.poll()
                    said = ActuatorRefusal(
                        f"The {what} stopped before it was ready (exit code {code}; its output is above)."
                    )
                raise LoggedRefusal(
                    f"{said} Nothing was trained.",
                    code=said.code,
                    facts=said.facts,
                    remedies=said.remedies,
                ) from None
        assert server is not None
        stopping = True
        try:
            if asleep:
                VllmControl(url, timeout=30.0).sleep()
            print(f"The {what} is up at {url}.", flush=True)
            yield url
        except KeyboardInterrupt:
            stopping = False
            print(f"Stopping  the {what} ...", flush=True)
            raise
        except Exception:
            if stopping and server.proc.poll() is None:
                stack.pop_all()
                print(f"(the output of the {what} is in {output})", file=sys.stderr)
            raise
        finally:
            ended = server.proc.poll()
            stop_vllm_server(server, grace_s=30.0)
            if stopping and ended is not None:
                stack.pop_all()
                show_tail(output, server.log_start)
                print(
                    f"actuator: the {what} stopped during the run (exit code {ended}; its output is above)",
                    file=sys.stderr,
                )


@contextlib.contextmanager
def managed_vllm_server(
    model: str,
    *,
    enable_lora: bool = True,
    max_loras: int = 6,
    max_lora_rank: int = 64,
    enable_sleep_mode: bool = False,
    port: int = 0,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    tool_call_parser: Any = None,
    log: Path | None = None,
) -> Iterator[str]:
    from actuator.recipes.hardware import SERVER_VLLM_SHARE

    share: Any = gpu_memory_utilization
    name = "gpu_memory_utilization"
    env_share = os.environ.get(_SHARE_ENV, "").strip()
    if share is None and env_share:
        name = _SHARE_ENV
        share = float(env_share) if env_share.replace(".", "", 1).isdigit() else env_share
    if share is None:
        share = SERVER_VLLM_SHARE
    elif isinstance(share, bool) or not isinstance(share, (int, float)) or not (0 < share <= 0.98):
        raise ActuatorRefusal(
            f"{name} must be a number in (0, 0.98], got {share!r}. Nothing was run."
        )
    if max_model_len is not None and max_model_len <= 0:
        raise ActuatorRefusal(f"max_model_len must be positive, got {max_model_len}.")
    cards = [card for card, _ in visible_gpus()]
    if not cards:
        raise ActuatorRefusal(
            "Starting a local vLLM server takes an NVIDIA GPU, and none is visible here. Nothing was run."
        )
    cfg = _config(
        model,
        port=port or find_free_local_port(),
        gpu_memory_utilization=round(float(share), 3),
        max_model_len=max_model_len or -1,
        max_num_seqs=32,
        enable_sleep_mode=enable_sleep_mode,
        weight_transfer_backend=None if enable_lora else "nccl",
        lora=_lora(max_lora_rank, max_loras) if enable_lora else None,
        env={"VLLM_SERVER_DEV_MODE": "1"},
        tool_call_parser=tool_call_parser,
        auto_parser=True,
    )
    where = "this GPU" if len(cards) == 1 else f"one of the {len(cards)} GPUs"
    with running(cfg, cards[-1], "vLLM server", where=where, log=log) as url:
        yield url
