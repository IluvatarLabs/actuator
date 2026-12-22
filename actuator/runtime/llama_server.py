"""Canonical loopback ``llama-server`` launcher, GGUF offload planner, and logprob parser.

Pure stdlib at import time (zero ``torch``, ``transformers``, ``trl``, or ``vllm`` imports).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.runtime._llama_server_offload import (
    GGUF_KV_TYPES,
    _ATTN_KV_TENSOR_RE as _ATTN_KV_TENSOR_RE,
    _BLK_LAYER_RE as _BLK_LAYER_RE,
    _CPU_FROZEN_TABLE_TOKENS as _CPU_FROZEN_TABLE_TOKENS,
    _DEFAULT_SUPPORTED_FLAGS,
    _GGUF_KV_BYTES_PER_ELEM as _GGUF_KV_BYTES_PER_ELEM,
    _GIB,
    _MOE_TENSOR_RE as _MOE_TENSOR_RE,
    _SSM_RECURRENT_TENSOR_RE as _SSM_RECURRENT_TENSOR_RE,
    _GgufHeaderLayout as _GgufHeaderLayout,
    _estimate_gguf_kv_cache_bytes_by_layer,
    _fit_trailing_layers as _fit_trailing_layers,
    _int_at as _int_at,
    _normalize_gguf_kv,
    _pos_int as _pos_int,
    _scan_gguf_header_layout,
    _select_llama_offload_flags,
    _verify_expected_shard_count as _verify_expected_shard_count,
    default_llama_cpu_threads,
    parse_llama_server_completion_logprobs,
    resolve_complete_gguf_shards,
)
from actuator.runtime._process import (
    ManagedServerHandle,
    assert_loopback_host,
    find_free_local_port,
    loopback_post_json,
    server_health,
    spawn_managed_server,
    stop_managed_server,
    wait_http_health,
)

logger = logging.getLogger(__name__)
DEFAULT_COMPLETION_TIMEOUT_S = 1800.0
_LLAMA_SERVER_FLAGS_CACHE: dict[str, frozenset[str]] = {}
LlamaServerHandle = ManagedServerHandle

__all__ = [
    "DEFAULT_COMPLETION_TIMEOUT_S",
    "GGUF_KV_TYPES",
    "LlamaServerHandle",
    "build_llama_server_argv",
    "build_llama_server_rollout_cmd",
    "default_llama_cpu_threads",
    "find_free_local_port",
    "format_llama_server_command",
    "llama_server_health",
    "llama_server_post_json",
    "llama_server_supported_flags",
    "parse_llama_server_completion_logprobs",
    "plan_llama_server_offload",
    "resolve_complete_gguf_shards",
    "resolve_llama_server_bin",
    "run_llama_server_rollouts",
    "scaled_llama_startup_timeout",
    "start_llama_server",
    "stop_llama_server",
    "wait_llama_server_ready",
]


def _locate_llama_server_once(*, tools_dir: Path | None = None) -> Path:
    from actuator.actuators._gguf_tools import LLAMA_CPP, locate_tools

    env_bin = os.environ.get("ACTUATOR_LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin).expanduser()
        if not cand.is_file():
            resolved = shutil.which(env_bin)
            if resolved:
                cand = Path(resolved)
        if not cand.is_file():
            raise ActuatorRefusal(
                f"ACTUATOR_LLAMA_SERVER_BIN points to {env_bin!r}, which does not exist.",
                code="export_tools_missing",
                facts={"tool": "llama-server", "env": "ACTUATOR_LLAMA_SERVER_BIN", "path": env_bin},
            )
        return cand.absolute()

    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if tools_dir is not None:
        candidate = tools_dir / "bin" / exe
        if candidate.is_file():
            return candidate.absolute()
    path = (locate_tools(need_perplexity=True) / "bin" / exe).absolute()
    if not path.is_file():
        from actuator import engine

        engine_line = (
            "The training engine installs llama.cpp's programs: install it from the app. "
            if engine.tools_missing()
            else ""
        )
        raise ActuatorRefusal(
            f"llama.cpp's llama-server is not installed beside this Actuator (looked for {path}). "
            f"{engine_line}It comes with llama.cpp's release {LLAMA_CPP}, whose programs go in {path.parent}.",
            code="export_tools_missing",
            facts={"tool": "llama.cpp", "path": str(path), "published": engine.tools_published()},
            remedies=({"addon": engine.ADDON},) if engine.tools_missing() else (),
        )
    return path


def resolve_llama_server_bin(*, tools_dir: Path | None = None, auto_install: bool = True) -> Path:
    """Resolve Actuator's pinned ``llama-server`` binary (honoring ``ACTUATOR_LLAMA_SERVER_BIN``)."""
    try:
        return _locate_llama_server_once(tools_dir=tools_dir)
    except ActuatorRefusal as exc:
        if (
            not auto_install
            or exc.code != "export_tools_missing"
            or os.environ.get("ACTUATOR_LLAMA_SERVER_BIN", "").strip()
        ):
            raise
    from actuator.actuators._gguf_tools import ensure_tools

    return _locate_llama_server_once(tools_dir=ensure_tools(need_perplexity=True))


def llama_server_supported_flags(server_bin: Path) -> frozenset[str]:
    """Probe ``llama-server --help`` once per binary path for optional CLI flag support."""
    key = str(server_bin)
    cached = _LLAMA_SERVER_FLAGS_CACHE.get(key)
    if cached is not None:
        return cached
    found: set[str] = set()
    try:
        done = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15.0,
            check=False,
            cwd=str(server_bin.parent),
        )
        text = f"{done.stdout or ''}\n{done.stderr or ''}"
        found = {
            f
            for f in (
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
            if f in text
        }
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("llama-server --help probe failed for %s: %s", server_bin, exc)
    res = frozenset(found)
    _LLAMA_SERVER_FLAGS_CACHE[key] = res
    return res


def plan_llama_server_offload(
    model_file: str | Path,
    *,
    vram_limit_gb: float | None = None,
    baseline_used_gib: float | None = None,
    context: int = 2048,
    parallel: int = 1,
    gpu_free_bytes: int | None = None,
    cpu_moe: int | bool | None = None,
    kv_quant: str | None = None,
    manifest_paths: Sequence[str | Path] = (),
    server_bin: Path | None = None,
) -> dict[str, Any]:
    """Compute model-agnostic ``llama-server`` offload flags from GGUF headers alone (<5 ms)."""
    from actuator.recipes.hardware import vram_limit_gib

    shards = resolve_complete_gguf_shards(
        model_file, manifest_paths=manifest_paths, check_header=True
    )
    layout = _scan_gguf_header_layout(shards)
    total_w = (
        layout.non_layer_bytes
        + sum(layout.dense_by_layer.values())
        + sum(layout.moe_by_layer.values())
    )
    is_moe = sum(layout.moe_by_layer.values()) > 0
    eff_limit = vram_limit_gib(vram_limit_gb)
    if gpu_free_bytes is not None and int(gpu_free_bytes) < 0:
        raise ValueError(f"gpu_free_bytes must be >= 0, got {gpu_free_bytes!r}.")

    kv_by_layer = _estimate_gguf_kv_cache_bytes_by_layer(
        layout, context=context, parallel=parallel, kv_quant=kv_quant
    )
    all_kv = sum(kv_by_layer.values())
    paused_b = int(max(0.6, float(baseline_used_gib or 0.6)) * _GIB)
    scratch_b = int((1.75 if (eff_limit is None or eff_limit >= 12.0) else 1.25) * _GIB)
    cands = (
        [int(float(eff_limit) * _GIB) - paused_b - scratch_b] if eff_limit is not None else []
    ) + ([int(gpu_free_bytes) - scratch_b] if gpu_free_bytes is not None else [])
    has_budget = bool(cands)
    gpu_budget = min(cands) if cands else total_w + all_kv
    if has_budget and gpu_budget < 0:
        raise ActuatorRefusal(
            (
                f"Insufficient GPU VRAM for llama-server rollout at context={int(context)} "
                f"(CUDA workspace {scratch_b / _GIB:.2f} GiB exceeds available budget)."
            ),
            code="oom",
            facts={
                "context": int(context),
                "parallel": int(parallel),
                "cuda_scratch_gib": round(scratch_b / _GIB, 3),
                "total_kv_est_gib": round(all_kv / _GIB, 3),
                "vram_limit_gb": eff_limit,
                "gpu_free_bytes": gpu_free_bytes,
            },
        )

    supported = (
        llama_server_supported_flags(server_bin)
        if server_bin is not None
        else _DEFAULT_SUPPORTED_FLAGS
    )
    flags, chosen_cpu_moe, chosen_ngl, est_gpu_w, gpu_kv, uses_cpu = _select_llama_offload_flags(
        layout,
        kv_by_layer,
        cpu_moe=cpu_moe,
        has_budget=has_budget,
        gpu_budget=gpu_budget,
        supported=supported,
        server_bin=server_bin,
    )
    if "--fit" in supported and (eff_limit is not None or uses_cpu):
        flags.extend(["--fit", "off"])
    if uses_cpu:
        flags.extend(
            ["--load-mode", "none"]
            if "--load-mode" in supported
            else (["--no-mmap"] if "--no-mmap" in supported else [])
        )

    gpu_layers = layout.n_layers if chosen_ngl >= layout.n_layers else max(0, chosen_ngl)
    gpu_attn = sum(
        1 for i in range(layout.n_layers - gpu_layers, layout.n_layers) if kv_by_layer.get(i, 0) > 0
    )
    return {
        "flags": flags,
        "architecture": layout.arch,
        "is_moe": is_moe,
        "n_layers": layout.n_layers,
        "gpu_attn_layers": gpu_attn,
        "total_attn_layers": sum(1 for v in kv_by_layer.values() if v > 0),
        "shard_count": len(shards),
        "cpu_moe": chosen_cpu_moe,
        "ngl": chosen_ngl,
        "uses_cpu_offload": uses_cpu,
        "cpu_threads": default_llama_cpu_threads() if uses_cpu else None,
        "kv_est_gib": round(gpu_kv / _GIB, 3),
        "total_kv_est_gib": round(all_kv / _GIB, 3),
        "runtime_overhead_gib": round((scratch_b + gpu_kv) / _GIB, 3),
        "est_gpu_weight_gib": round(est_gpu_w / _GIB, 3),
        "total_weight_gib": round(total_w / _GIB, 3),
        "target_weight_gib": round(
            (max(0, gpu_budget - gpu_kv) if has_budget else total_w) / _GIB, 3
        ),
    }


def build_llama_server_argv(
    server_bin: str | Path,
    model_file: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    context: int,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
    lora_gguf: str | Path | None = None,
) -> list[str]:
    """Build a loopback-only ``llama-server`` argv with KV quantization, CPU-MoE, and LoRA flags."""
    if not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        raise ActuatorRefusal(f"llama-server context must be a positive integer, got {context!r}.")
    argv = [
        str(server_bin),
        "-m",
        str(model_file),
        "--host",
        assert_loopback_host(host, label="llama-server"),
        "--port",
        str(int(port)),
        "-c",
        str(int(context)),
        "-np",
        "1",
        "--no-webui",
    ]
    norm_kv = _normalize_gguf_kv(kv_quant)
    if norm_kv is not None:
        argv.extend(["-ctk", norm_kv, "-ctv", norm_kv, "-fa", "on"])
    if cpu_moe is not None and int(cpu_moe) > 0:
        argv.extend(["--n-cpu-moe", str(int(cpu_moe))])
    if lora_gguf is not None:
        argv.extend(["--lora", str(lora_gguf)])
    return argv


def build_llama_server_rollout_cmd(
    server_bin: Path,
    model_file: str | Path,
    *,
    port: int,
    context: int,
    parallel: int = 1,
    lora_gguf: str | Path | None = None,
    kv_quant: str | None = None,
    offload_flags: Sequence[str] = (),
    threads: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a loopback-only single-GPU ``llama-server`` launch command for GRPO rollouts."""
    shards = resolve_complete_gguf_shards(model_file, check_header=True)
    supported = llama_server_supported_flags(server_bin)
    cmd = [
        str(server_bin),
        "-m",
        str(shards[0]),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "-c",
        str(max(256, int(context))),
        "-np",
        str(max(1, int(parallel))),
    ]
    if "--no-webui" in supported:
        cmd.append("--no-webui")
    user_flags = {str(a).split("=", 1)[0] for a in (*offload_flags, *extra_args)}
    if not ({"-sm", "--split-mode"} & user_flags):
        cmd.extend(
            ["-sm", "none"]
            if "-sm" in supported
            else (["--split-mode", "none"] if "--split-mode" in supported else [])
        )
    if not ({"-mg", "--main-gpu"} & user_flags) and "--main-gpu" in supported:
        cmd.extend(["--main-gpu", "0"])
    cmd.extend(str(f) for f in offload_flags)
    if threads is not None and int(threads) > 0 and not ({"-t", "--threads"} & user_flags):
        cmd.extend(["-t", str(int(threads))])
    norm_kv = _normalize_gguf_kv(kv_quant)
    if norm_kv is not None:
        cmd.extend(["-ctk", norm_kv, "-ctv", norm_kv, "-fa", "on"])
    if lora_gguf is not None:
        lora_path = Path(os.path.abspath(os.path.expanduser(str(lora_gguf))))
        if not lora_path.is_file():
            raise ActuatorRefusal(
                f"LoRA GGUF adapter not found at {lora_path}.",
                code="incompatible_block",
                facts={"lora_gguf": str(lora_path)},
            )
        cmd.extend(["--lora", str(lora_path)])
    cmd.extend(str(a) for a in extra_args)
    return cmd


def format_llama_server_command(
    model_path: str | Path = "model.gguf",
    *,
    context: int | None = 4096,
    kv_quant: str | None = None,
    kv_quant_v: str | None = None,
    cpu_moe_layers: int = 0,
    lora_gguf: str | Path | None = None,
) -> str:
    """Build a ready-to-paste shell-escaped ``llama-server`` launch command string."""
    parts = ["llama-server", "-m", str(model_path)]
    if context is not None:
        parts.extend(["-c", str(int(context))])
    if kv_quant is not None:
        kv = kv_quant.strip().lower()
        parts.extend(
            [
                "-fa",
                "on",
                "-ctk",
                kv,
                "-ctv",
                kv_quant_v.strip().lower() if kv_quant_v is not None else kv,
            ]
        )
    if cpu_moe_layers > 0:
        parts.extend(["--n-cpu-moe", str(int(cpu_moe_layers))])
    if lora_gguf is not None:
        parts.extend(["--lora", str(lora_gguf)])
    return shlex.join(parts)


def scaled_llama_startup_timeout(model_file: Path, base_timeout: float = 900.0) -> float:
    """Scale ``llama-server`` startup timeout cleanly for large multi-shard GGUF models."""
    env_raw = os.environ.get("ACTUATOR_LLAMA_SERVER_STARTUP_TIMEOUT", "").strip()
    if env_raw:
        try:
            val = float(env_raw)
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            logger.debug("Ignoring invalid ACTUATOR_LLAMA_SERVER_STARTUP_TIMEOUT=%r", env_raw)
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths

    shards = resolve_gguf_shard_paths(model_file) or ((model_file,) if model_file.is_file() else ())
    return min(
        3600.0,
        max(
            float(base_timeout),
            600.0 + (sum(s.stat().st_size for s in shards if s.is_file()) / _GIB) * 15.0,
        ),
    )


def start_llama_server(
    cmd: Sequence[str],
    *,
    port: int,
    host: str = "127.0.0.1",
    cwd: Path | None = None,
    log_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    cuda_visible_devices: str | None = None,
    start_new_session: bool = True,
) -> LlamaServerHandle:
    """Launch a loopback ``llama-server`` subprocess in its own process group."""
    child_env = dict(os.environ)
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
        label="llama-server",
    )


def wait_llama_server_ready(
    handle: LlamaServerHandle, *, timeout_s: float = 900.0, poll_interval_s: float = 0.25
) -> float:
    """Wait until ``handle`` answers ``GET /health`` with HTTP 200; return elapsed seconds."""
    boot_s = wait_http_health(
        handle.proc,
        f"{handle.base_url}/health",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        request_timeout_s=2.0,
        log_path=handle.log_path,
        label="llama-server",
    )
    handle.startup_s = round(boot_s, 3)
    return boot_s


def stop_llama_server(
    handle: LlamaServerHandle,
    *,
    grace_s: float = 15.0,
    verify_vram: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Terminate ``handle``'s process group cleanly and run optional VRAM release verification."""
    return stop_managed_server(handle, grace_s=grace_s, verify_vram=verify_vram)


def llama_server_post_json(
    base_url: str, endpoint: str, payload: Mapping[str, Any], *, timeout_s: float = 120.0
) -> dict[str, Any]:
    """POST JSON to a loopback ``llama-server`` endpoint."""
    return loopback_post_json(
        f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}", payload, timeout=timeout_s
    )


def llama_server_health(base_url: str, *, timeout_s: float = 3.0) -> bool:
    """Return True if a loopback ``llama-server`` answers ``GET /health`` with HTTP 200."""
    return server_health(base_url, timeout_s=timeout_s)


def _checked_server_post(
    base_url: str,
    endpoint: str,
    payload: Mapping[str, Any],
    *,
    model_name: str,
    log_hint: str,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    try:
        return llama_server_post_json(base_url, endpoint, payload, timeout_s=timeout_s)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise ActuatorRefusal(
            (
                "The comparison with the full-size model did not run: llama.cpp's "
                f"llama-server answered HTTP {exc.code} for {model_name} ({body or exc.reason}"
                f"); {log_hint}."
            )
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ActuatorRefusal(
            (
                "The comparison with the full-size model did not run: llama.cpp's "
                f"llama-server stopped answering for {model_name} ({exc}); {log_hint}."
            )
        ) from exc


def _timing_entry(
    resp: Mapping[str, Any], prompt_len: int, n_raw: int, wall_s: float
) -> dict[str, Any]:
    raw_t = resp.get("timings")
    if isinstance(raw_t, Mapping):
        return {
            "prompt_n": int(raw_t.get("prompt_n") or prompt_len),
            "predicted_n": int(raw_t.get("predicted_n") or n_raw),
            "prompt_ms": float(raw_t.get("prompt_ms") or 0.0),
            "predicted_ms": float(raw_t.get("predicted_ms") or 0.0),
            "prompt_per_second": float(raw_t["prompt_per_second"])
            if raw_t.get("prompt_per_second") is not None
            else None,
            "predicted_per_second": float(raw_t["predicted_per_second"])
            if raw_t.get("predicted_per_second") is not None
            else None,
            "wall_seconds": wall_s,
        }
    return {
        "prompt_n": prompt_len,
        "predicted_n": n_raw,
        "prompt_ms": 0.0,
        "predicted_ms": wall_s * 1000.0,
        "prompt_per_second": None,
        "predicted_per_second": n_raw / wall_s if n_raw else None,
        "wall_seconds": wall_s,
    }


def run_llama_server_rollouts(
    server_bin: Path,
    model_file: Path,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    rollout_tokens: int,
    eval_context: int,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
    log: Path | None = None,
    cwd: Path | None = None,
    options: Mapping[str, Any] | None = None,
) -> tuple[list[list[int]], list[str], list[bool]]:
    """Run greedy completions on an ephemeral loopback ``llama-server`` with guaranteed teardown."""
    opts = options or {}
    template_kwargs = opts.get("template_kwargs")
    startup_timeout = opts.get("startup_timeout")
    lora_gguf = opts.get("lora_gguf")
    timings_out = opts.get("timings_out")
    resolved_lora = Path(lora_gguf).expanduser().absolute() if lora_gguf is not None else None
    if resolved_lora is not None and not resolved_lora.is_file():
        raise ActuatorRefusal(
            f"LoRA GGUF file not found at {resolved_lora}.",
            code="incompatible_block",
            facts={"lora_gguf": str(resolved_lora)},
        )

    work_dir = cwd or model_file.parent
    log_hint = f"its output is in {log}" if log is not None else "its output is above"
    port = find_free_local_port()
    ctx = max(int(eval_context), int(rollout_tokens) + 256)
    cmd = build_llama_server_argv(
        server_bin,
        model_file,
        port=port,
        context=ctx,
        kv_quant=kv_quant,
        cpu_moe=cpu_moe,
        lora_gguf=resolved_lora,
    )
    srv_log = work_dir / f"llama-server-{port}.log"
    handle = start_llama_server(cmd, port=port, cwd=work_dir, log_path=srv_log)
    try:
        try:
            wait_llama_server_ready(
                handle,
                timeout_s=float(startup_timeout)
                if startup_timeout is not None
                else scaled_llama_startup_timeout(model_file),
                poll_interval_s=0.15,
            )
        except (RuntimeError, TimeoutError) as exc:
            raise ActuatorRefusal(
                (
                    "The comparison with the full-size model did not run: llama.cpp's "
                    f"llama-server did not become ready for {model_file.name}; {log_hint}."
                )
            ) from exc

        special = {"add_special": True, "parse_special": True}
        bos = [
            int(t)
            for t in _checked_server_post(
                handle.base_url,
                "/tokenize",
                {"content": "", **special},
                model_name=model_file.name,
                log_hint=log_hint,
            ).get("tokens")
            or ()
        ]
        room = max(1, ctx - int(rollout_tokens) - 1)
        token_seqs = []
        texts = []
        stopped = []
        for prompt in prompts:
            if isinstance(prompt, str):
                text = prompt
            else:
                laid: dict[str, Any] = {
                    "messages": [dict(t) for t in prompt],
                    **({"chat_template_kwargs": dict(template_kwargs)} if template_kwargs else {}),
                }
                text = str(
                    _checked_server_post(
                        handle.base_url,
                        "/apply-template",
                        laid,
                        model_name=model_file.name,
                        log_hint=log_hint,
                    ).get("prompt")
                    or ""
                )
            ids = [
                int(t)
                for t in _checked_server_post(
                    handle.base_url,
                    "/tokenize",
                    {"content": text, **special},
                    model_name=model_file.name,
                    log_hint=log_hint,
                ).get("tokens")
                or ()
            ]
            if len(ids) > room:
                head = bos if bos and ids[: len(bos)] == bos else []
                ids = head + ids[len(ids) - (room - len(head)) :]
            t0 = time.monotonic()
            resp = _checked_server_post(
                handle.base_url,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": int(rollout_tokens),
                    "temperature": 0.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "return_tokens": True,
                    "cache_prompt": False,
                },
                model_name=model_file.name,
                log_hint=log_hint,
                timeout_s=DEFAULT_COMPLETION_TIMEOUT_S,
            )
            wall_s = max(1e-6, time.monotonic() - t0)
            raw_tokens = resp.get("tokens")
            if not isinstance(raw_tokens, list):
                raise ActuatorRefusal(
                    (
                        "The comparison with the full-size model did not run: llama-server "
                        f"returned no generated token ids for {model_file.name}; {log_hint}."
                    )
                )
            seq = [int(t) for t in raw_tokens]
            eos_flag = resp.get("stop_type") == "eos"
            if eos_flag and seq:
                seq = seq[:-1]
            token_seqs.append(seq[: int(rollout_tokens)])
            texts.append(str(resp.get("content") or ""))
            stopped.append(eos_flag)
            if isinstance(timings_out, list):
                timings_out.append(_timing_entry(resp, len(ids), len(raw_tokens), wall_s))
        return token_seqs, texts, stopped
    finally:
        stop_llama_server(handle, grace_s=5.0)
        if srv_log.is_file():
            captured = srv_log.read_text(encoding="utf-8", errors="replace")
            if log is not None:
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"$ {shlex.join(cmd)}\n{captured}")
            else:
                print(captured, file=sys.stderr, flush=True)
            with contextlib.suppress(OSError):
                srv_log.unlink()
