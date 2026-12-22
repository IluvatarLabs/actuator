"""Hardened local-Docker bridge between Actuator and OpenEnv + Harbor external harnesses.

Pure stdlib at import time; re-exports sandbox auditing (:mod:`_harbor_sandbox`) and
guarded capture ASGI / HMAC auth (:mod:`_harbor_capture`), and orchestrates
:class:`HarborOpenEnvBridge`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._harbor_capture import (
    ALLOWED_UPSTREAM_PATHS,
    DENIED_CONTROL_PATHS,
    SENSITIVE_HEADERS,
    TrajectoryAuthManager,
    VerifiedTrajectoryToken,
    _HardenedCaptureRuntime,
    _MappedSessionRegistry,
    _probe_served_max_model_len,
    _usage_tokens_from_obj,
    build_guarded_capture_asgi,
    extract_bearer_token,
    is_allowed_upstream_path,
    normalize_openenv_llm_url,
    sanitize_headers_and_secrets,
    write_sanitized_trace,
)
from actuator.adapters.trl._harbor_sandbox import (
    ALLOWED_PATCH_FILES,
    ISOLATION_POLICY,
    MAX_IMAGE_LABEL_LEN,
    MINIMAL_CONTAINER_ENV_KEYS,
    RELAY_IMAGE,
    RESERVED_PATCH_ENV_KEYS,
    RESERVED_PROXY_ENV_KEYS,
    TASK_CAP_DROP,
    HarborPolicyUnavailable,
    SandboxSecurityError,
    _DEFAULT_CONTAINER_ENV,
    _RELAY_ALIAS,
    _RELAY_SOCKET,
    _refuse_container_runs,
    assert_task_sandbox_safe,
    build_container_env,
    build_hardened_compose_overlay,
    build_request_sampling_overrides,
    cleanup_run_containers,
    create_run_network,
    discover_harbor_tasks,
    ensure_network_isolation_probe,
    ensure_secure_dir,
    environment_links,
    isolated_task_config,
    load_harness_patch_overlay,
    sanitize_compose_and_task,
    stage_isolated_task,
    stage_trials_dir,
    start_capture_relay,
    stop_capture_relay,
    stop_cleanly_on_sigterm,
    validate_harness_patch_dir,
    verify_trial_network_policy,
    write_secure_json,
    write_secure_text,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import RolloutRequest, RolloutResult, RolloutTurn
from actuator.net.auth import generate_token

__all__ = [
    "ALLOWED_PATCH_FILES",
    "ALLOWED_UPSTREAM_PATHS",
    "DENIED_CONTROL_PATHS",
    "ISOLATION_POLICY",
    "MAX_IMAGE_LABEL_LEN",
    "MINIMAL_CONTAINER_ENV_KEYS",
    "RELAY_IMAGE",
    "RESERVED_PATCH_ENV_KEYS",
    "RESERVED_PROXY_ENV_KEYS",
    "SENSITIVE_HEADERS",
    "TASK_CAP_DROP",
    "HarborOpenEnvBridge",
    "HarborPolicyUnavailable",
    "SandboxSecurityError",
    "TrajectoryAuthManager",
    "VerifiedTrajectoryToken",
    "assert_task_sandbox_safe",
    "build_container_env",
    "build_guarded_capture_asgi",
    "build_hardened_compose_overlay",
    "build_request_sampling_overrides",
    "cleanup_run_containers",
    "create_run_network",
    "discover_harbor_tasks",
    "ensure_network_isolation_probe",
    "ensure_secure_dir",
    "environment_links",
    "extract_bearer_token",
    "is_allowed_upstream_path",
    "isolated_task_config",
    "load_harness_patch_overlay",
    "normalize_openenv_llm_url",
    "sanitize_compose_and_task",
    "sanitize_headers_and_secrets",
    "stage_isolated_task",
    "stage_trials_dir",
    "start_capture_relay",
    "stop_capture_relay",
    "stop_cleanly_on_sigterm",
    "validate_harness_patch_dir",
    "verify_trial_network_policy",
    "write_sanitized_trace",
    "write_secure_json",
    "write_secure_text",
]

_SHUTDOWN_ERROR_MARKERS: tuple[str, ...] = (
    "sandbox supervisor is shutting down",
    "supervisor is shutting down",
)


def _sanitize_id_segment(raw: str, *, max_len: int = 40) -> str:
    return (re.sub(r"[^A-Za-z0-9_-]", "_", str(raw)).strip("_-") or "item")[:max_len]


def _is_supervisor_shutting_down() -> bool:
    sup_mod = sys.modules.get("openenv.harbor.supervisor")
    sup = getattr(sup_mod, "_supervisor", None) if sup_mod is not None else None
    return (
        bool(getattr(sup, "_closing", False) or getattr(sup, "_handling", False))
        if sup is not None
        else False
    )


def _is_supervisor_shutdown_error(exc_or_text: Any) -> bool:
    return exc_or_text is not None and any(
        m in str(exc_or_text).lower() for m in _SHUTDOWN_ERROR_MARKERS
    )


def _chain_pending_supervisor_sigterm() -> None:
    import signal

    sup_mod = sys.modules.get("openenv.harbor.supervisor")
    sup = getattr(sup_mod, "_supervisor", None) if sup_mod is not None else None
    if sup is None:
        return
    cleanup = getattr(sup, "_cleanup", None)
    if cleanup is not None and cleanup.done() and not cleanup.cancelled():
        exc: BaseException | None = None
        with contextlib.suppress(asyncio.InvalidStateError, asyncio.CancelledError):
            exc = cleanup.exception()
        if isinstance(exc, BaseException):
            with contextlib.suppress(AttributeError, TypeError):
                sup._cleanup = None
            raise exc
    if threading.current_thread() is threading.main_thread() and bool(
        getattr(sup, "_handling", False)
    ):
        previous = getattr(sup, "_previous", None)
        chain = getattr(sup, "_chain", None)
        if isinstance(previous, dict) and signal.SIGTERM in previous and callable(chain):
            chain(signal.SIGTERM)


def _watch_trial_exceptions(trial: Any, seen: list[str]) -> None:
    original = getattr(trial, "_record_exception", None)
    if not callable(original):
        return

    def _record(exc: BaseException) -> Any:
        seen.append(type(exc).__name__)
        return original(exc)

    with contextlib.suppress(AttributeError, TypeError):
        trial._record_exception = _record


def _trial_exception_types(trial: Any, seen: Sequence[str]) -> list[str]:
    if seen:
        return list(seen)
    kind = getattr(
        getattr(getattr(trial, "result", None), "exception_info", None), "exception_type", None
    )
    return [str(kind)] if kind else []


def _convert_harbor_rollout(
    raw: Any,
    *,
    req: RolloutRequest,
    trace_path: Path | None = None,
    trial_exceptions: Sequence[str] = (),
    usage_override: Mapping[str, int] | None = None,
) -> RolloutResult:
    """Convert an OpenEnv ``HarborRolloutResult`` into Actuator's frozen ``RolloutResult``."""
    turns: list[RolloutTurn] = []
    n_tool_calls = output_tokens = reasoning_tokens = 0
    final_text = ""
    for idx, turn in enumerate(getattr(raw, "turns", None) or ()):
        out_ids = tuple(int(x) for x in (getattr(turn, "completion_token_ids", None) or ()))
        tcalls = tuple(dict(tc) for tc in (getattr(turn, "tool_calls", None) or ()))
        text = str(getattr(turn, "text", "") or "")
        if text:
            final_text = text
        n_tool_calls += max(len(tcalls), int(getattr(turn, "n_tools", 0) or 0))
        output_tokens += len(out_ids)
        turns.append(
            RolloutTurn(
                turn_idx=int(getattr(turn, "turn", idx)),
                prompt_ids=tuple(int(x) for x in (getattr(turn, "prompt_token_ids", None) or ())),
                output_ids=out_ids,
                output_logprobs=tuple(
                    float(x) for x in (getattr(turn, "per_token_logps", None) or ())
                ),
                tool_calls=tcalls,
                assistant_text=text,
            )
        )
    if output_tokens == 0:
        output_tokens = int(getattr(raw, "n_trainable_tokens", 0) or 0)
    if output_tokens == 0:
        raw_usage = getattr(raw, "usage", None)
        if isinstance(raw_usage, Mapping):
            u_out, u_reas = _usage_tokens_from_obj({"usage": raw_usage})
            output_tokens = u_out or output_tokens
            reasoning_tokens = u_reas or reasoning_tokens
    if usage_override is not None:
        output_tokens = output_tokens or max(0, int(usage_override.get("output_tokens", 0) or 0))
        reasoning_tokens = reasoning_tokens or max(
            0, int(usage_override.get("reasoning_tokens", 0) or 0)
        )

    findings = [str(f) for f in (getattr(raw, "findings", None) or ())]
    turn_mismatch = sum(1 for f in findings if "mismatch" in f.lower())
    if str(getattr(raw, "atif", "") or "").upper() == "MISMATCH":
        turn_mismatch = max(turn_mismatch, 1)

    raw_ok = bool(getattr(raw, "ok", False))
    raw_reward = getattr(raw, "reward", None)
    raw_error = getattr(raw, "error", None)
    raw_exc = getattr(raw, "exception_type", None)
    exc_types = set(trial_exceptions) | ({str(raw_exc)} if raw_exc else set())
    common = {
        "task_id": req.task_id,
        "group_id": req.group_id,
        "attempt_idx": req.attempt_idx,
        "harness_name": req.harness.name,
        "n_tool_calls": n_tool_calls,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "wall_s": float(getattr(raw, "wall_s", 0.0) or 0.0),
        "turns": tuple(turns),
        "turn_mismatch": turn_mismatch,
        "final_text": final_text,
        "atif_path": trace_path,
    }

    timed_out = None
    to_reward = 0.0
    if "VerifierTimeoutError" in exc_types:
        timed_out = "verifier"
    elif (
        "AgentTimeoutError" in exc_types
        and raw_reward is not None
        and not isinstance(raw_reward, bool)
    ):
        with contextlib.suppress(TypeError, ValueError):
            val = float(raw_reward)
            if math.isfinite(val):
                timed_out = "agent"
                to_reward = val
    if timed_out is not None:
        return RolloutResult(
            ok=False,
            reward=to_reward,
            correctness=to_reward,
            infra_error=None,
            timed_out=timed_out,
            **common,
        )
    if not raw_ok or raw_reward is None:
        if raw_error:
            err = f"{raw_exc}: {raw_error}" if raw_exc else str(raw_error)
        elif raw_reward is None:
            err = "verifier produced no reward (container or verifier failure)"
        else:
            err = "rollout reported ok=False without error message"
        return RolloutResult(ok=False, reward=0.0, correctness=0.0, infra_error=err, **common)
    rval = float(raw_reward)
    return RolloutResult(ok=True, reward=rval, correctness=rval, infra_error=None, **common)


def _run_coroutine_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class HarborOpenEnvBridge:
    """In-process hardened OpenEnv + Harbor bridge implementing ``HarnessRolloutProtocol``."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        port: int = 0,
        trials_dir: Path | None = None,
        trace_dir: Path | None = None,
        reward_key: str = "",
        force_build: bool = False,
        keep_sandbox: bool = False,
        max_output_tokens: int = 2048,
        provider: str = "openai",
        api_key: str | None = None,
        auth_header: str = "Authorization",
        sampling: dict[str, Any] | None = None,
        eval_sampling: dict[str, Any] | None = None,
        purpose: str = "auto",
        capture_level: str = "tokens",
        max_concurrent_containers: int = 1,
        on_rollout_complete: Callable[[RolloutResult], None] | None = None,
        rollout_fn: Callable[..., Any] | None = None,
        capture_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.auth = TrajectoryAuthManager(run_id=run_id)
        self.run_id = self.auth.run_id
        self._port = port
        self._trials_dir = trials_dir
        self._trace_dir = trace_dir
        self._reward_key = reward_key
        self._force_build = force_build
        self._keep_sandbox = keep_sandbox
        self._max_output_tokens = max_output_tokens
        self._provider = provider
        self._api_key = api_key
        self._auth_header = auth_header
        self._sampling = dict(sampling) if sampling is not None else None
        self._eval_sampling = dict(eval_sampling) if eval_sampling is not None else None
        self._purpose = purpose
        self._capture_level = capture_level
        self._max_concurrent_containers = max(1, int(max_concurrent_containers))
        self._on_rollout_complete = on_rollout_complete
        self._rollout_fn = rollout_fn
        self._capture_factory = capture_factory
        self._harness_images: dict[str, Any] = {}
        self._prebaked: dict[tuple[str, str, str], Any] = {}
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_batches: dict[str, dict[str, Any]] = {}

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    def request_cancel(self) -> None:
        """Signal any in-flight rollout batch to abort promptly so shutdown cleans its containers."""
        self._cancel_event.set()
        with self._active_lock:
            records = list(self._active_batches.values())
        for rec in records:
            abort = rec.get("shutdown_abort")
            if isinstance(abort, threading.Event):
                abort.set()
            loop = rec.get("loop")
            tasks = rec.get("tasks")
            if loop is not None and tasks and not loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda tl=tasks: [t.cancel() for t in list(tl) if not t.done()]
                    )

    def _cleanup_batch_resources(self, batch_id: str, record: dict[str, Any]) -> None:
        runtime = record.get("runtime")
        if runtime is not None:
            with contextlib.suppress(Exception):
                runtime.stop()
        relay_dir = record.get("relay_dir")
        if relay_dir is not None or record.get("relay_started"):
            with contextlib.suppress(Exception):
                stop_capture_relay(batch_id)
            if relay_dir is not None:
                shutil.rmtree(relay_dir, ignore_errors=True)
        if not self._keep_sandbox:
            staged_dir = record.get("staged_dir")
            with contextlib.suppress(Exception):
                cleanup_run_containers(batch_id, staged_dir, network_name=record.get("run_network"))
            if staged_dir is not None:
                shutil.rmtree(
                    staged_dir if record.get("owns_staged_dir") else staged_dir / "tasks",
                    ignore_errors=True,
                )

    def cleanup_active_batches(self) -> None:
        with self._active_lock:
            pending = list(self._active_batches.items())
        for bid, rec in pending:
            self._cleanup_batch_resources(bid, rec)
            with self._active_lock:
                self._active_batches.pop(bid, None)
        if not self._keep_sandbox:
            with contextlib.suppress(Exception):
                cleanup_run_containers(self.run_id)

    @property
    def harness_images(self) -> list[dict[str, Any]]:
        return [img.to_dict() for img in self._harness_images.values()]

    def _prebake_requests(
        self, req_list: Sequence[RolloutRequest]
    ) -> tuple[dict[int, str], dict[int, str]]:
        from actuator.adapters.trl.harbor_prebake import (
            HarnessImageError,
            ensure_harness_image,
            harness_install_class,
            prebaked_harness_name,
        )
        from actuator.harness.contracts import resolve_harness_version

        harness_by_idx: dict[int, str] = {}
        image_by_idx: dict[int, str] = {}
        installs: dict[str, bool] = {}
        for idx, req in enumerate(req_list):
            name = req.harness.name
            if name not in installs:
                try:
                    installs[name] = harness_install_class(name) is not None
                except KeyError as exc:
                    raise HarnessImageError(f"Unknown harness {name!r}: {exc}") from None
            if not installs[name]:
                continue
            try:
                version = resolve_harness_version(name, req.harness.version)
            except ValueError as exc:
                raise HarnessImageError(str(exc)) from None
            if version is None:
                raise HarnessImageError(
                    (
                        f"No release pinned for harness {name!r}; set harness_versions. "
                        "Nothing was run."
                    )
                )
            ck = (str(req.task_dir), name, version)
            image = self._prebaked.get(ck)
            if image is None:
                image = ensure_harness_image(
                    req.task_dir,
                    name,
                    version,
                    container_env=_DEFAULT_CONTAINER_ENV,
                    rebuild=self._force_build,
                )
                if image is None:
                    continue
                self._prebaked[ck] = image
                self._harness_images.setdefault(image.image, image)
            harness_by_idx[idx], image_by_idx[idx] = (
                prebaked_harness_name(name, version),
                image.image,
            )
        return harness_by_idx, image_by_idx

    @staticmethod
    def _stage_requests(
        req_list: Sequence[RolloutRequest], staged_dir: Path, image_by_idx: Mapping[int, str]
    ) -> dict[int, Path]:
        staged: dict[tuple[str, str], Path] = {}
        by_idx: dict[int, Path] = {}
        for idx, req in enumerate(req_list):
            src = Path(req.task_dir).resolve()
            image = image_by_idx.get(idx, "")
            key = (str(src), image)
            dest = staged.get(key)
            if dest is None:
                digest = hashlib.sha256(f"{src}\0{image}".encode()).hexdigest()[:16]
                dest = stage_isolated_task(
                    src, staged_dir / "tasks" / digest / src.name, docker_image=image or None
                )
                staged[key] = dest
            by_idx[idx] = dest
        return by_idx

    def _load_openenv(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        cap = self._capture_factory
        roll = self._rollout_fn
        if cap is None:
            from openenv.core.harness.capture import CaptureServer

            cap = CaptureServer
        if roll is None:
            from openenv.harbor.rollout import run_rollout

            roll = run_rollout
        return cap, roll

    def _persist_trace(
        self,
        req: RolloutRequest,
        raw_result: Any,
        *,
        traj_token: str,
        exception_types: Sequence[str] = (),
    ) -> Path | None:
        if self._trace_dir is None:
            return None
        identity = json.dumps(
            [
                req.group_id,
                req.task_id,
                req.attempt_idx,
                req.harness.name,
                str(req.harness_patch_dir or ""),
                req.model_name,
                req.seed,
            ],
            default=str,
        )
        stem = (
            f"{_sanitize_id_segment(req.task_id, max_len=48)}-"
            f"{_sanitize_id_segment(req.group_id, max_len=48)}-a{req.attempt_idx}-"
            f"{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
        )
        trace_path = self._trace_dir / f"{stem}.json"
        n = 1
        while trace_path.exists():
            n += 1
            trace_path = self._trace_dir / f"{stem}-{n}.json"
        body_payload = {
            "task_id": req.task_id,
            "group_id": req.group_id,
            "attempt_idx": req.attempt_idx,
            "harness": req.harness.name,
            "ok": bool(getattr(raw_result, "ok", False)),
            "reward": getattr(raw_result, "reward", None),
            "error": getattr(raw_result, "error", None),
            "harbor_exceptions": list(exception_types),
            "findings": list(getattr(raw_result, "findings", None) or ()),
            "turns": [
                {
                    "turn": int(getattr(t, "turn", i)),
                    "text": str(getattr(t, "text", "") or ""),
                    "tool_calls": list(getattr(t, "tool_calls", None) or ()),
                }
                for i, t in enumerate(getattr(raw_result, "turns", None) or ())
            ],
        }
        return write_sanitized_trace(
            trace_path,
            headers={},
            body_text=json.dumps(body_payload, sort_keys=True),
            metadata={"run_id": self.run_id, "task_id": req.task_id},
            extra_secrets=(self.auth.run_secret, traj_token),
        )

    @staticmethod
    def _validate_requests(
        req_list: Sequence[RolloutRequest],
    ) -> tuple[dict[int, tuple[Path, str]], dict[int, dict[str, Any]]]:
        patch_overlays: dict[int, tuple[Path, str]] = {}
        sampling_overrides: dict[int, dict[str, Any]] = {}
        for idx, req in enumerate(req_list):
            assert_task_sandbox_safe(req.task_dir, allow_task_env=req.harness.allow_task_env)
            if req.harness_patch_dir is not None:
                rp = validate_harness_patch_dir(req.harness_patch_dir)
                patch_overlays[idx] = (rp, load_harness_patch_overlay(rp))
            ov = build_request_sampling_overrides(
                seed=req.seed, reasoning_effort=req.harness.reasoning_effort
            )
            if ov:
                sampling_overrides[idx] = ov
        return patch_overlays, sampling_overrides

    def _prepare_batch_env(
        self,
        req_list: Sequence[RolloutRequest],
        batch_id: str,
        staged_dir: Path,
        batch_record: dict[str, Any],
        real_harbor: bool,
    ) -> dict[str, Any]:
        if _is_supervisor_shutting_down() or self._cancel_event.is_set():
            raise RuntimeError("rollout bridge or supervisor is shutting down; not starting batch")
        capture_factory, rollout_fn = self._load_openenv()
        first = req_list[0]
        upstream_url = normalize_openenv_llm_url(first.guard_url or first.llm_url)
        model_name = first.model_name or first.harness.model
        served_max = _probe_served_max_model_len(
            first.llm_url, model_name=model_name, api_key=self._api_key
        )
        if served_max is None and first.guard_url and first.guard_url != first.llm_url:
            served_max = _probe_served_max_model_len(
                upstream_url, model_name=model_name, api_key=self._api_key
            )
        eff_max_out = (
            min(self._max_output_tokens, max(256, served_max // 2))
            if served_max is not None
            else self._max_output_tokens
        )

        prebaked_harness: dict[int, str] = {}
        task_by_idx: dict[int, Path] = {}
        run_network = batch_record["run_network"]
        relay_dir = None
        if real_harbor:
            _refuse_container_runs()
            ensure_network_isolation_probe()
            prebaked_harness, image_by_idx = self._prebake_requests(req_list)
            task_by_idx = self._stage_requests(req_list, staged_dir, image_by_idx)
            if _is_supervisor_shutting_down() or self._cancel_event.is_set():
                raise RuntimeError("rollout bridge or supervisor is shutting down")
            run_network = create_run_network(batch_id)
            relay_dir = Path(tempfile.mkdtemp(prefix="actuator-relay-"))
            os.chmod(relay_dir, 0o700)
            with self._active_lock:
                batch_record["run_network"], batch_record["relay_dir"] = run_network, relay_dir

        capture = capture_factory(
            llm_url=upstream_url,
            model=model_name,
            port=self._port,
            max_output_tokens=eff_max_out,
            api_key=self._api_key,
            auth_header=self._auth_header,
            capture_level=self._capture_level if first.capture_tokens else "text",
            provider=self._provider,
            admin_key=generate_token(32),
            max_model_calls=first.harness.agent_step_limit,
        )
        runtime: _HardenedCaptureRuntime | None = None
        if hasattr(capture, "app") and self._capture_factory is None:
            runtime = _HardenedCaptureRuntime(
                capture=capture,
                auth_manager=self.auth,
                port=self._port,
                uds_path=relay_dir / _RELAY_SOCKET if relay_dir is not None else None,
                served_max_model_len=served_max,
            )
            runtime.start()
            with self._active_lock:
                batch_record["runtime"] = runtime
            local_url = runtime.url
            token_map = runtime.token_map
            overlays = runtime.trajectory_overlays
            usage = runtime.usage_totals
        else:
            local_url = getattr(capture, "url", "http://127.0.0.1:0")
            token_map = {}
            overlays = {}
            usage = {}

        if real_harbor:
            if runtime is None or relay_dir is None:
                raise ActuatorRefusal(
                    "Real Harbor rollouts need Actuator's own capture proxy behind the relay.",
                    code="relay_unavailable",
                )
            if _is_supervisor_shutting_down() or self._cancel_event.is_set():
                raise RuntimeError("rollout bridge or supervisor is shutting down")
            with self._active_lock:
                batch_record["relay_started"] = True
            container_url = start_capture_relay(
                batch_id, run_network, relay_dir / _RELAY_SOCKET, health_token=runtime.health_token
            )
            proxy_host = _RELAY_ALIAS
        else:
            container_url = local_url
            proxy_host = str(urllib.parse.urlsplit(local_url).hostname or "")

        return {
            "capture": capture,
            "rollout_fn": rollout_fn,
            "prebaked_harness": prebaked_harness,
            "task_by_idx": task_by_idx,
            "run_network": run_network,
            "local_url": local_url,
            "container_url": container_url,
            "proxy_host": proxy_host,
            "token_map": token_map,
            "overlays": overlays,
            "usage": usage,
        }

    async def _execute_one(
        self, idx: int, req: RolloutRequest, sem: asyncio.Semaphore, ctx: Mapping[str, Any]
    ) -> RolloutResult:
        shutdown_abort: threading.Event = ctx["shutdown_abort"]
        policy_errors: list[ActuatorRefusal] = ctx["policy_errors"]
        async with sem:
            if (
                _is_supervisor_shutting_down()
                or shutdown_abort.is_set()
                or self._cancel_event.is_set()
            ):
                shutdown_abort.set()
                raise RuntimeError(
                    "rollout bridge or supervisor is shutting down; aborting remaining rollouts"
                )
            safe_group = _sanitize_id_segment(req.group_id, max_len=48)
            safe_traj = _sanitize_id_segment(f"{idx}-{req.task_id}-a{req.attempt_idx}", max_len=64)
            traj_token = self.auth.issue_token(safe_group, safe_traj)
            patch_info = ctx["patch_overlays"].get(idx)
            resolved_patch = patch_info[0] if patch_info is not None else None
            overlay_text = patch_info[1] if patch_info is not None else ""
            sampling_ov = ctx["sampling_overrides"].get(idx)
            if overlay_text or sampling_ov:
                ctx["overlays"][traj_token] = {
                    "overlay_text": overlay_text,
                    "sampling_overrides": dict(sampling_ov or {}),
                }

            overlay_path = ctx["staged_dir"] / f"actuator-hardening-{safe_traj}.json"
            write_secure_json(
                overlay_path,
                build_hardened_compose_overlay(
                    req.harness,
                    run_id=ctx["batch_id"],
                    run_network=ctx["run_network"],
                    harness_patch_dir=resolved_patch,
                ),
            )
            container_env = build_container_env(
                req.harness,
                proxy_url=ctx["container_url"],
                traj_token=traj_token,
                harness_patch_dir=resolved_patch,
            )
            reg_proxy = _MappedSessionRegistry(
                ctx["capture"].registry, ctx["token_map"], lambda tok=traj_token: tok
            )
            started = time.monotonic()
            seen_excs = []
            trials_seen = []

            def _on_trial(trial: Any) -> None:
                trials_seen.append(trial)
                _watch_trial_exceptions(trial, seen_excs)
                try:
                    from harbor.models.task.config import normalize_allowed_hosts

                    trial.config.agent.extra_allowed_hosts = normalize_allowed_hosts(
                        [ctx["proxy_host"]]
                    )
                    verify_trial_network_policy(trial, agent_hosts=[ctx["proxy_host"]])
                except (SandboxSecurityError, HarborPolicyUnavailable) as exc:
                    policy_errors.append(exc)
                    raise

            try:
                raw = await ctx["rollout_fn"](
                    task_dir=ctx["task_by_idx"].get(idx, req.task_dir),
                    harness=ctx["prebaked_harness"].get(idx, req.harness.name),
                    sandbox=req.harness.sandbox,
                    registry=reg_proxy,
                    intercept_url=ctx["container_url"],
                    local_intercept_url=ctx["local_url"],
                    model=req.model_name or req.harness.model,
                    trials_dir=ctx["staged_dir"],
                    dataset=req.harness.dataset,
                    reward_key=self._reward_key,
                    require_reward=True,
                    keep_sandbox=self._keep_sandbox,
                    agent_timeout_sec=req.harness.agent_timeout_sec,
                    agent_step_limit=req.harness.agent_step_limit,
                    force_build=self._force_build and idx not in ctx["prebaked_harness"],
                    capture_level=self._capture_level if req.capture_tokens else "text",
                    inference=getattr(ctx["capture"], "inference", None),
                    sampling=self._sampling,
                    eval_sampling=self._eval_sampling,
                    purpose=self._purpose,
                    on_trial_created=_on_trial if ctx["real_harbor"] else None,
                    environment_kwargs={
                        "extra_docker_compose": [str(overlay_path)],
                        "override_memory_mb": int(req.harness.memory_mb),
                        "persistent_env": container_env,
                    },
                )
            except (SandboxSecurityError, HarborPolicyUnavailable):
                raise
            except Exception as exc:
                if (
                    _is_supervisor_shutdown_error(exc)
                    or _is_supervisor_shutting_down()
                    or self._cancel_event.is_set()
                    or shutdown_abort.is_set()
                ):
                    shutdown_abort.set()
                    raise
                res = RolloutResult(
                    task_id=req.task_id,
                    group_id=req.group_id,
                    attempt_idx=req.attempt_idx,
                    harness_name=req.harness.name,
                    ok=False,
                    reward=0.0,
                    correctness=0.0,
                    n_tool_calls=0,
                    output_tokens=0,
                    wall_s=round(time.monotonic() - started, 3),
                    infra_error=f"{type(exc).__name__}: {str(exc)[:400]}",
                )
            else:
                if policy_errors:
                    raise policy_errors[0]
                raw_err = getattr(raw, "error", None)
                if not bool(getattr(raw, "ok", False)) and (
                    _is_supervisor_shutdown_error(raw_err) or _is_supervisor_shutting_down()
                ):
                    shutdown_abort.set()
                    raise RuntimeError(
                        str(raw_err or "sandbox supervisor is shutting down; rollout aborted")
                    )
                exc_types = (
                    _trial_exception_types(trials_seen[-1], seen_excs) if trials_seen else []
                )
                trace_path = self._persist_trace(
                    req, raw, traj_token=traj_token, exception_types=exc_types
                )
                res = _convert_harbor_rollout(
                    raw,
                    req=req,
                    trace_path=trace_path,
                    trial_exceptions=exc_types,
                    usage_override=ctx["usage"].pop(traj_token, None),
                )
            finally:
                ctx["overlays"].pop(traj_token, None)
                ctx["token_map"].pop(traj_token, None)
                ctx["usage"].pop(traj_token, None)

            if self._on_rollout_complete is not None:
                self._on_rollout_complete(res)
            return res

    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        """Execute a batch of rollout requests through the hardened OpenEnv + Harbor bridge."""
        with stop_cleanly_on_sigterm():
            return self._run_rollouts(requests)

    def _run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        req_list = list(requests)
        if not req_list:
            return []
        patch_overlays, sampling_overrides = self._validate_requests(req_list)
        batch_id = f"{self.run_id[:48]}-{secrets.token_hex(4)}"
        if self._trials_dir is not None:
            staged_dir = ensure_secure_dir(self._trials_dir) / batch_id
            staged_dir.mkdir(mode=0o700)
        else:
            staged_dir = stage_trials_dir(batch_id)

        shutdown_abort = threading.Event()
        batch_record: dict[str, Any] = {
            "staged_dir": staged_dir,
            "owns_staged_dir": self._trials_dir is None,
            "run_network": f"actuator-{batch_id}",
            "relay_dir": None,
            "relay_started": False,
            "runtime": None,
            "shutdown_abort": shutdown_abort,
            "loop": None,
            "tasks": [],
        }
        with self._active_lock:
            self._active_batches[batch_id] = batch_record
        try:
            real_harbor = self._rollout_fn is None
            env_ctx = self._prepare_batch_env(
                req_list, batch_id, staged_dir, batch_record, real_harbor
            )
            ctx = {
                **env_ctx,
                "batch_id": batch_id,
                "staged_dir": staged_dir,
                "real_harbor": real_harbor,
                "patch_overlays": patch_overlays,
                "sampling_overrides": sampling_overrides,
                "shutdown_abort": shutdown_abort,
                "policy_errors": [],
            }

            async def _execute_all() -> list[RolloutResult]:
                sem = asyncio.Semaphore(self._max_concurrent_containers)
                tasks = [
                    asyncio.create_task(self._execute_one(i, r, sem, ctx))
                    for i, r in enumerate(req_list)
                ]
                with self._active_lock:
                    batch_record["loop"], batch_record["tasks"] = asyncio.get_running_loop(), tasks
                if self._cancel_event.is_set() or shutdown_abort.is_set():
                    for t in tasks:
                        t.cancel()
                try:
                    return list(await asyncio.gather(*tasks))
                except BaseException:
                    shutdown_abort.set()
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

            return _run_coroutine_sync(_execute_all())
        finally:
            with self._active_lock:
                batch_record["loop"], batch_record["tasks"] = None, []
            self._cleanup_batch_resources(batch_id, batch_record)
            with self._active_lock:
                self._active_batches.pop(batch_id, None)
            _chain_pending_supervisor_sigterm()
