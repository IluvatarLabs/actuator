"""vLLM and MOPD server orchestration built on canonical ``actuator.runtime.vllm_server`` and ``actuator.net.ssrf``."""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from actuator.cli._render import labelled
from actuator.cli.launch._vllm_commands import (
    _NoRedirectHandler as _NoRedirectHandler,
    _extract_chat_template_text as _extract_chat_template_text,
    _generates_with_vllm as _generates_with_vllm,
    _mopd_managed_teachers,
    _mopd_student_max_model_len,
    _read_cached_chat_template as _read_cached_chat_template,
    _replace_cli_flag as _replace_cli_flag,
    _resolve_lora_config as _resolve_lora_config,
    _resolve_vllm_port as _resolve_vllm_port,
    _resolve_vllm_tool_call_parser as _resolve_vllm_tool_call_parser,
    _round_vllm_lora_rank as _round_vllm_lora_rank,
    _serves as _serves,
    _uses_sleep_wake_1gpu as _uses_sleep_wake_1gpu,
    _validate_teacher_probe_url as _validate_teacher_probe_url,
    _validate_vllm_gpu_memory_utilization as _validate_vllm_gpu_memory_utilization,
    allocate_ephemeral_loopback_port,
    build_mopd_student_server_command,
    build_mopd_teacher_server_command,
    build_vllm_server_command,
    plan_mopd_gpu_partition,
    probe_teacher_server_url,
)
from actuator.cli.launch.process import (
    VLLM_HOST,
    VLLM_PORT,
    VLLM_URL,
    LoggedRefusal,
    _show_tail,
    _tail,
    visible_gpus,
)
from actuator.errors import ActuatorRefusal
from actuator.runtime.vllm_server import start_vllm_server, stop_vllm_server, vllm_health


def _healthy(url: str = VLLM_URL) -> bool:
    return vllm_health(url, timeout_s=5.0)


def _refuse_taken_port(url: str = VLLM_URL) -> None:
    if _healthy(url):
        raise ActuatorRefusal(
            (
                f"A server already answers at {url}, where the vLLM server this run starts "
                "listens. Stop it (an earlier run's server, or one started by hand) and run "
                "again. Nothing was trained."
            )
        )


def _wait_until_up(
    server: subprocess.Popen[Any],
    output: IO[bytes] | None,
    log: Path | None = None,
    *,
    url: str = VLLM_URL,
) -> None:
    while True:
        code = server.poll()
        if code is not None:
            if log is not None:
                _show_tail(log)
                raise LoggedRefusal(
                    (
                        "The vLLM server that writes the model's answers stopped before it "
                        f"was ready (exit code {code}; its output is above). Nothing was "
                        "trained."
                    )
                )
            tail_txt = _tail(output) if output is not None else ""
            raise ActuatorRefusal(
                (
                    "The vLLM server that writes the model's answers stopped before it was "
                    f"ready (exit code {code}). Its last lines:\n{tail_txt}\nNothing was "
                    "trained."
                )
            )
        if _healthy(url):
            return
        time.sleep(2)


def _temp_vllm_log() -> Path:
    fd, raw = tempfile.mkstemp(prefix="actuator-vllm-", suffix=".log")
    os.close(fd)
    return Path(raw)


@contextlib.contextmanager
def _spawn_managed_vllm(
    command: list[str],
    env_overrides: Mapping[str, str],
    server_url: str,
    card: str,
    *,
    role_label: str,
    plain: bool,
    log: Path | None = None,
) -> Iterator[str]:
    _refuse_taken_port(server_url)
    print(
        (
            f"Starting MOPD {role_label} vLLM server on "
            f"{'a serving GPU' if plain else f'GPU {card} ({server_url})'}."
        ),
        flush=True,
    )
    port = urllib.parse.urlsplit(server_url).port or VLLM_PORT
    tmp_log = None if log is not None else _temp_vllm_log()
    log_file = log or tmp_log
    handle = start_vllm_server(
        command,
        port=port,
        host=VLLM_HOST,
        env=env_overrides,
        cuda_visible_devices=card,
        log_path=log_file,
        start_new_session=os.name == "posix",
    )
    interrupted = False
    try:
        with (
            log_file.open("rb")
            if log is None and log_file is not None
            else contextlib.nullcontext()
        ) as out_stream:
            _wait_until_up(handle.proc, out_stream, log, url=server_url)
        yield server_url
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        if interrupted:
            print(labelled("Stopping", [f"MOPD {role_label} vLLM server ..."])[0], flush=True)
        stop_vllm_server(handle, grace_s=30.0)
        if tmp_log is not None:
            with contextlib.suppress(OSError):
                tmp_log.unlink()


@contextlib.contextmanager
def _mopd_servers(
    recipe: Any,
    cards: Sequence[tuple[str, int | None]],
    gpus: int,
    *,
    plain: bool,
    log: Path | None = None,
) -> Iterator[tuple[str, dict[str, str]]]:
    student_max_len = _mopd_student_max_model_len(recipe)
    external_teachers = dict(getattr(recipe.transform, "teacher_server_urls", None) or {})
    if external_teachers:
        for _, url in sorted(external_teachers.items()):
            probe_teacher_server_url(url, student_max_model_len=student_max_len)
        managed_teachers: dict[str, str] = {}
    else:
        managed_teachers = _mopd_managed_teachers(recipe)
    plan = plan_mopd_gpu_partition(cards, trainer_gpus=gpus, teacher_ids=list(managed_teachers))
    used_ports: set[int] = set()

    def _next_port() -> int:
        for _ in range(32):
            cand = allocate_ephemeral_loopback_port()
            if cand not in used_ports:
                used_ports.add(cand)
                return cand
        raise ActuatorRefusal("Could not allocate distinct loopback ports for MOPD vLLM servers.")

    with contextlib.ExitStack() as stack:
        resolved_urls = dict(external_teachers)
        for tid, model_spec in sorted(managed_teachers.items()):
            t_cmd, t_env, t_url = build_mopd_teacher_server_command(
                model_spec,
                port=_next_port(),
                student_max_model_len=student_max_len,
                gpu_memory_utilization=plan["teacher_gpu_utils"][tid],
            )
            stack.enter_context(
                _spawn_managed_vllm(
                    t_cmd,
                    t_env,
                    t_url,
                    plan["teacher_cards"][tid],
                    role_label=f"teacher ({tid})",
                    plain=plain,
                    log=log,
                )
            )
            resolved_urls[tid] = t_url
        s_cmd, s_env, s_url = build_mopd_student_server_command(
            recipe,
            port=_next_port(),
            gpu_memory_utilization=plan["student_gpu_util"],
            max_model_len=student_max_len,
        )
        stack.enter_context(
            _spawn_managed_vllm(
                s_cmd,
                s_env,
                s_url,
                plan["student_card"],
                role_label="student",
                plain=plain,
                log=log,
            )
        )
        yield s_url, resolved_urls


@contextlib.contextmanager
def _vllm_server(
    recipe: Any,
    card: str,
    *,
    plain: bool,
    log: Path | None = None,
    vllm_port: int | str | None = None,
    enable_lora: bool | None = None,
    enable_sleep_mode: bool = False,
    **options: Any,
) -> Iterator[str]:
    from actuator.recipes.schema import hub_source

    allowed = {"max_loras", "max_lora_rank", "start_awake", "enable_auto_tool_choice"}
    bad = [k for k in options if k not in allowed]
    if bad:
        raise TypeError(f"_vllm_server() got an unexpected keyword argument {bad[0]!r}")
    start_awake = bool(options.get("start_awake", False))
    command, env_overrides, server_url = build_vllm_server_command(
        recipe,
        vllm_port=vllm_port,
        enable_lora=enable_lora,
        max_loras=options.get("max_loras"),
        max_lora_rank=options.get("max_lora_rank"),
        enable_sleep_mode=enable_sleep_mode,
        enable_auto_tool_choice=options.get("enable_auto_tool_choice"),
    )
    _refuse_taken_port(server_url)
    repo, _ = hub_source(recipe.model)
    where = (
        ("this GPU (sleep/wake mode)" if enable_sleep_mode else "a GPU of its own")
        if plain
        else (f"GPU {card} (sleep/wake mode)" if enable_sleep_mode else f"GPU {card}")
    )
    print(
        (
            f"Starting the vLLM server that writes the model's answers, on {where}; it loads "
            f"{repo} first."
        ),
        flush=True,
    )
    port = urllib.parse.urlsplit(server_url).port or VLLM_PORT
    tmp_log = None if log is not None else _temp_vllm_log()
    log_file = log or tmp_log
    handle = start_vllm_server(
        command,
        port=port,
        host=VLLM_HOST,
        env=env_overrides,
        cuda_visible_devices=card,
        log_path=log_file,
        start_new_session=True,
    )
    up = interrupted = False
    try:
        with (
            log_file.open("rb")
            if log is None and log_file is not None
            else contextlib.nullcontext()
        ) as out_stream:
            _wait_until_up(handle.proc, out_stream, log, url=server_url)
        up = True
        if enable_sleep_mode and not start_awake:
            _put_vllm_to_sleep(server_url)
        if enable_sleep_mode:
            msg = (
                "The sleep-mode vLLM server is up; sharing this GPU for rollouts and training."
                if plain
                else f"Sleep-mode vLLM server is up at {server_url} on GPU {card}."
            )
        else:
            msg = (
                "The vLLM server is up on a GPU of its own; training on the others."
                if plain
                else f"vLLM server is up at {server_url} on GPU {card}; training on the others."
            )
        print(msg, flush=True)
        yield server_url
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        try:
            ended = handle.proc.poll()
            if interrupted:
                print(labelled("Stopping", ["the vLLM server ..."])[0], flush=True)
            stop_vllm_server(handle, grace_s=30.0)
            if up and ended is not None and not interrupted:
                if log is not None:
                    said = f"; its output is in {log}"
                elif tmp_log is not None and tmp_log.is_file():
                    with tmp_log.open("rb") as st:
                        said = f". Its last lines:\n{_tail(st)}"
                else:
                    said = ""
                print(
                    f"actuator: the vLLM server stopped during the run (exit code {ended}){said}",
                    file=sys.stderr,
                )
        finally:
            if tmp_log is not None:
                with contextlib.suppress(OSError):
                    tmp_log.unlink()


def _normalize_vllm_root_url(vllm_base_url: str) -> str:
    cleaned = str(vllm_base_url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"invalid vllm_base_url {vllm_base_url!r}; expected http:// or https:// URL"
        )
    return cleaned


def _put_vllm_to_sleep(url: str, *, level: int = 1) -> None:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/sleep?level={int(level)}", data=b"", method="POST"
    )
    with contextlib.suppress(OSError), urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def wake_vllm_server(vllm_base_url: str, *, sleep_level: int = 1, timeout: float = 60.0) -> None:
    try:
        base = _normalize_vllm_root_url(vllm_base_url)
    except ValueError:
        return
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/wake_up", data=b"", method="POST"),
            timeout=float(timeout),
        ) as resp:
            resp.read()
            status = int(resp.status)
    except (urllib.error.HTTPError, OSError):
        return
    if 200 <= status < 300 and int(sleep_level) >= 2:
        req = urllib.request.Request(
            f"{base}/collective_rpc",
            data=json.dumps({"method": "reload_weights"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with (
            contextlib.suppress(urllib.error.HTTPError, OSError),
            urllib.request.urlopen(req, timeout=float(timeout)) as resp,
        ):
            resp.read()


def register_lora_adapter(
    vllm_base_url: str, lora_name: str, lora_path: Path | str, *, timeout: float = 60.0
) -> str:
    base = _normalize_vllm_root_url(vllm_base_url)
    cleaned_name = str(lora_name or "").strip()
    if not cleaned_name:
        raise ValueError("lora_name must be a non-empty string")
    resolved_path = Path(lora_path).expanduser().resolve()
    if not resolved_path.is_dir():
        raise RuntimeError(
            f"LoRA adapter directory does not exist for {cleaned_name!r}: {resolved_path}"
        )
    payload = json.dumps(
        {"lora_name": cleaned_name, "lora_path": str(resolved_path), "load_inplace": False}
    ).encode("utf-8")

    def _post_load() -> tuple[int, str]:
        req = urllib.request.Request(
            f"{base}/v1/load_lora_adapter",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            return int(err.code), err.read().decode("utf-8", errors="replace")
        except OSError as exc:
            raise RuntimeError(
                f"vLLM POST /v1/load_lora_adapter for {cleaned_name!r} failed: {exc}"
            ) from exc

    status, body = _post_load()
    if status == 400 and (
        "already been loaded" in body.lower() or "already loaded" in body.lower()
    ):
        unload_lora_adapter(base, cleaned_name, timeout=min(30.0, float(timeout)))
        status, body = _post_load()
    if not (200 <= status < 300):
        raise RuntimeError(
            (
                f"vLLM POST /v1/load_lora_adapter for {cleaned_name!r} failed with HTTP "
                f"{status}: {body[:400]}"
            )
        )
    return cleaned_name


def unload_lora_adapter(vllm_base_url: str, lora_name: str, *, timeout: float = 30.0) -> None:
    cleaned_name = str(lora_name or "").strip()
    if not cleaned_name:
        return
    try:
        base = _normalize_vllm_root_url(vllm_base_url)
    except ValueError:
        return
    req = urllib.request.Request(
        f"{base}/v1/unload_lora_adapter",
        data=json.dumps({"lora_name": cleaned_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with (
        contextlib.suppress(urllib.error.HTTPError, OSError),
        urllib.request.urlopen(req, timeout=float(timeout)) as resp,
    ):
        resp.read()


@contextlib.contextmanager
def managed_vllm_server(
    model: str,
    *,
    enable_lora: bool = True,
    max_loras: int = 6,
    max_lora_rank: int = 64,
    enable_sleep_mode: bool = False,
    start_awake: bool = True,
    port: int = 0,
    **options: Any,
) -> Iterator[str]:
    """Start a loopback vLLM server on an ephemeral port, yield its URL, and stop it on exit."""
    allowed = {
        "gpu_index",
        "gpu_memory_utilization",
        "max_model_len",
        "tool_call_parser",
        "enable_auto_tool_choice",
    }
    bad = [k for k in options if k not in allowed]
    if bad:
        raise TypeError(f"managed_vllm_server() got an unexpected keyword argument {bad[0]!r}")
    raw_gpu_util = options.get("gpu_memory_utilization")
    if raw_gpu_util is None:
        env_u = (os.environ.get("ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION") or "").strip()
        if env_u:
            try:
                raw_gpu_util = float(env_u)
            except ValueError as exc:
                raise ActuatorRefusal(
                    (
                        "ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION must be a finite number in (0, "
                        f"0.98], got {env_u!r}. Nothing was run."
                    )
                ) from exc
    if raw_gpu_util is not None and (
        isinstance(raw_gpu_util, bool)
        or not isinstance(raw_gpu_util, (int, float))
        or not math.isfinite(float(raw_gpu_util))
        or not (0.0 < float(raw_gpu_util) <= 0.98)
    ):
        raise ActuatorRefusal(
            (
                "gpu_memory_utilization must be a finite number in (0, 0.98], got "
                f"{raw_gpu_util!r}. Nothing was run."
            )
        )
    max_model_len = options.get("max_model_len")
    if max_model_len is not None and (
        isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len <= 0
    ):
        raise ActuatorRefusal(
            f"max_model_len must be a positive integer, got {max_model_len!r}. Nothing was run."
        )

    cards = visible_gpus()
    gpu_index = options.get("gpu_index")
    if gpu_index is not None:
        card = (
            cards[gpu_index][0]
            if (cards and -len(cards) <= gpu_index < len(cards))
            else str(gpu_index)
        )
    else:
        if not cards:
            raise ActuatorRefusal(
                (
                    "Starting a managed local vLLM server requires at least one visible CUDA "
                    "GPU, and none is visible here. Nothing was run."
                )
            )
        card = cards[-1][0]

    trainer_args: dict[str, Any] = {}
    if raw_gpu_util is not None:
        trainer_args["vllm_gpu_memory_utilization"] = float(raw_gpu_util)
    if max_model_len is not None:
        trainer_args["vllm_max_model_length"] = int(max_model_len)
    tp = options.get("tool_call_parser")
    if tp is not None:
        trainer_args["vllm_tool_call_parser"] = tp
    stub = types.SimpleNamespace(
        model=str(model),
        trainer_args=trainer_args,
        trainer_settings=None,
        training=None,
        transform=None,
        lora=None,
        lora_args={},
    )
    resolved_port = int(port) if int(port) > 0 else allocate_ephemeral_loopback_port()
    with _vllm_server(
        stub,
        card,
        plain=False,
        log=None,
        vllm_port=resolved_port,
        enable_lora=bool(enable_lora),
        max_loras=max(1, int(max_loras)),
        max_lora_rank=max(8, int(max_lora_rank)),
        enable_sleep_mode=bool(enable_sleep_mode),
        start_awake=bool(start_awake),
        enable_auto_tool_choice=bool(options.get("enable_auto_tool_choice", True)),
    ) as server_url:
        yield server_url
