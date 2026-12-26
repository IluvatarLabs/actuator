"""llama.cpp ``llama-server`` launcher, command builder, and loopback HTTP helper."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.http import LoopbackHTTPClient
from actuator.runtime._llama_server_offload import (
    GGUF_KV_TYPES as GGUF_KV_TYPES,
    _GIB,
    _normalize_gguf_kv,
    parse_llama_server_completion_logprobs as parse_llama_server_completion_logprobs,
    plan_llama_server_offload as plan_llama_server_offload,
    resolve_complete_gguf_shards,
)
from actuator.runtime._process import (
    assert_loopback_host,
    spawn_managed_server,
    stop_managed_server,
    wait_managed_ready,
)

start_llama_server = functools.partial(spawn_managed_server, label="llama-server")
wait_llama_server_ready = functools.partial(
    wait_managed_ready, timeout_s=900.0, poll_interval_s=0.25, request_timeout_s=2.0
)
stop_llama_server = stop_managed_server
_BIN_ENV = "ACTUATOR_LLAMA_SERVER_BIN"
_TIMEOUT_ENV = "ACTUATOR_LLAMA_SERVER_STARTUP_TIMEOUT"
_KNOWN_FLAGS = (
    "--fit",
    "--load-mode",
    "--no-mmap",
    "--cpu-moe",
    "--n-cpu-moe",
    "--no-webui",
    "-sm",
    "--split-mode",
    "--main-gpu",
)


def resolve_llama_server_bin(*, tools_dir: Path | None = None, auto_install: bool = True) -> Path:
    from actuator.actuators import _gguf_tools

    named = os.environ.get(_BIN_ENV, "").strip()
    if named:
        found = Path(named).expanduser()
        found = found if found.is_file() else Path(shutil.which(named) or found)
        if found.is_file():
            return found.absolute()
        raise ActuatorRefusal(
            f"{_BIN_ENV} points to {named!r}, which does not exist.",
            code="export_tools_missing",
            facts={"tool": "llama-server", "env": _BIN_ENV, "path": named},
        )
    beside = _gguf_tools.program(tools_dir, "llama-server") if tools_dir else None
    if beside and beside.is_file():
        return beside.absolute()
    return _gguf_tools.find("llama-server", fetch=auto_install, then="").absolute()


@functools.cache
def llama_server_supported_flags(server_bin: Path) -> frozenset[str]:
    try:
        done = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15.0,
            check=False,
            cwd=server_bin.parent,
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    text = done.stdout + done.stderr
    return frozenset(flag for flag in _KNOWN_FLAGS if flag in text)


def build_llama_server_argv(
    server_bin: str | Path,
    model_file: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    context: int,
    parallel: int = 1,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
    lora_gguf: str | Path | None = None,
) -> list[str]:
    if type(context) is not int or context <= 0:
        raise ActuatorRefusal(f"llama-server context must be a positive integer, got {context!r}.")
    argv = [
        str(server_bin),
        "-m",
        str(model_file),
        "--host",
        assert_loopback_host(host, label="llama-server"),
        "--port",
        str(port),
        "-c",
        str(context),
        "-np",
        str(parallel),
        "--no-webui",
    ]
    kv = _normalize_gguf_kv(kv_quant)
    if kv:
        argv += ["-ctk", kv, "-ctv", kv, "-fa", "on"]
    if cpu_moe:
        argv += ["--n-cpu-moe", str(cpu_moe)]
    if lora_gguf is not None:
        path = Path(lora_gguf).expanduser().absolute()
        if not path.is_file():
            raise ActuatorRefusal(
                f"LoRA GGUF adapter not found at {path}.",
                code="incompatible_block",
                facts={"lora_gguf": str(path)},
            )
        argv += ["--lora", str(path)]
    return argv


def build_llama_server_rollout_cmd(
    server_bin: Path,
    model_file: str | Path,
    *,
    port: int,
    context: int,
    parallel: int = 1,
    lora_gguf: str | Path | None = None,
    offload_flags: Sequence[str] = (),
    threads: int | None = None,
) -> list[str]:
    knows = llama_server_supported_flags(server_bin)
    argv = build_llama_server_argv(
        server_bin,
        resolve_complete_gguf_shards(model_file)[0],
        port=port,
        context=max(256, context),
        parallel=parallel,
        lora_gguf=lora_gguf,
    )
    if "--no-webui" not in knows:
        argv.remove("--no-webui")
    split = next((f for f in ("-sm", "--split-mode") if f in knows), None)
    return [
        *argv,
        *((split, "none") if split else ()),
        *(("--main-gpu", "0") if "--main-gpu" in knows else ()),
        *(("-t", str(threads)) if threads else ()),
        *offload_flags,
    ]


def format_llama_server_command(
    model_path: str | Path = "model.gguf",
    *,
    context: int | None = 4096,
    kv_quant: str | None = None,
    kv_quant_v: str | None = None,
    cpu_moe: int | None = None,
    lora_gguf: str | Path | None = None,
) -> str:
    return shlex.join(
        [
            "llama-server",
            "-m",
            str(model_path),
            *(("-c", str(context)) if context is not None else ()),
            *(
                ("-fa", "on", "-ctk", kv_quant.lower(), "-ctv", (kv_quant_v or kv_quant).lower())
                if kv_quant is not None
                else ()
            ),
            *(("--n-cpu-moe", str(cpu_moe)) if cpu_moe else ()),
            *(("--lora", str(lora_gguf)) if lora_gguf is not None else ()),
        ]
    )


def scaled_llama_startup_timeout(model_file: Path) -> float:
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths

    with contextlib.suppress(ValueError):
        asked = float(os.environ.get(_TIMEOUT_ENV) or 0)
        if math.isfinite(asked) and asked > 0:
            return asked
    shards = resolve_gguf_shard_paths(model_file) or [model_file]
    return min(
        3600.0,
        max(900.0, 600.0 + 15.0 * sum(s.stat().st_size for s in shards if s.is_file()) / _GIB),
    )


def llama_server_post_json(
    base_url: str, endpoint: str, payload: Mapping[str, Any], *, timeout_s: float = 120.0
) -> dict[str, Any]:
    return dict(
        LoopbackHTTPClient(base_url, timeout=timeout_s, max_retries=0)
        .post(endpoint, json_body=payload)
        .json()
    )
