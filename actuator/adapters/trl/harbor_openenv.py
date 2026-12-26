"""Runs agent harnesses on Harbor tasks in local Docker, through OpenEnv, behind the capture guard."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import json
import logging
import math
import re
import secrets
import shutil
import signal
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.adapters.trl._grpo_shared import run_async, slug_name
from actuator.adapters.trl.tito_proxy import AgentProxy, _refused
from actuator.adapters.trl._harbor_sandbox import (
    _refuse_container_runs,
    assert_task_sandbox_safe,
    build_container_env,
    build_hardened_compose_overlay,
    cleanup_run_containers,
    CONTAINER_ENV,
    create_run_network,
    discover_harbor_tasks as discover_harbor_tasks,
    ensure_network_isolation_probe,
    ensure_secure_dir,
    HarborPolicyUnavailable,
    ISOLATION_POLICY as ISOLATION_POLICY,
    read_harness_patch,
    RELAY_ALIAS,
    RELAY_SOCKET,
    SandboxSecurityError,
    sanitize_compose_and_task as sanitize_compose_and_task,
    scrub_host_llm_env as scrub_host_llm_env,
    stage_isolated_task,
    stage_trials_dir,
    start_relay,
    TASK_CAP_DROP as TASK_CAP_DROP,
    verify_trial_network_policy,
    write_secure_json,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    RolloutRequest,
    RolloutResult,
    RolloutTurn,
    resolve_harness_version,
)
from actuator.net.redact import SENSITIVE_HEADERS, redact_headers, redact_mapping, redact_text
from actuator.proxy.policy import CHAT_PATH, MODELS_PATH
from actuator.proxy.relay import json_response
from actuator.runtime._process import stops_on_sigterm
from actuator.runtime.vllm_server import VllmControl

logger = logging.getLogger(__name__)
_REPLY_TIMEOUT_S = 600.0
_SAFE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def sanitize_headers_and_secrets(
    headers: Mapping[str, str] | None,
    body_text: str | None = None,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[dict[str, str], str]:
    kept = {k: v for k, v in (headers or {}).items() if k.strip().lower() not in SENSITIVE_HEADERS}
    return (
        redact_headers(kept, extra_secrets=extra_secrets)[0],
        redact_text(body_text or "", extra_secrets=extra_secrets)[0],
    )


def write_sanitized_trace(
    trace_path: Path,
    *,
    headers: Mapping[str, str] | None,
    body_text: str | None,
    metadata: Mapping[str, Any] | None = None,
    extra_secrets: Sequence[str] = (),
) -> Path:
    clean, body = sanitize_headers_and_secrets(headers, body_text, extra_secrets=extra_secrets)
    record: dict[str, Any] = {"headers": clean, "body": body}
    if metadata is not None:
        record["metadata"] = redact_mapping(dict(metadata), extra_secrets=extra_secrets)[0]
    return write_secure_json(trace_path, record)


def openenv_llm_url(url: str) -> str:
    """The base address OpenEnv wants, whichever route of it ``url`` names."""
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"invalid OpenEnv llm_url {url!r}")
    path = parts.path.rstrip("/")
    for route in ("/chat/completions", "/completions", "/responses", "/messages"):
        path = path.removesuffix(route)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path or "/v1", "", ""))


def served_context_length(llm_url: str, model: str | None) -> int | None:
    """The longest sequence the server at ``llm_url`` takes, when it says."""
    models = VllmControl(openenv_llm_url(llm_url), timeout=2.0, headers={}).models() or []
    models.sort(key=lambda served: served.get("id") != model)
    lengths = [served.get("max_model_len") for served in models]
    return next((length for length in lengths if isinstance(length, int) and length > 0), None)


class RolloutProxy(AgentProxy):
    """The agent proxy for harnesses in containers, reached over a Unix socket.

    OpenEnv keeps each reply in its rollout's session, and checks and exports the rollout from
    there. ``overlays`` holds, by rollout, what the run adds to its calls: a ``text`` for the
    system turn, and the fields of its ``body``.
    """

    def __init__(
        self, llm_url: str, *, socket: Path, level: str, context: int | None, **asked: Any
    ):
        self.level = level
        sampling: Mapping[str, Any] = {}
        if level == "tokens":
            from openenv.core.harness.capture.upstream import NON_POLICY_SAMPLING as sampling
        super().__init__(
            llm_url, sampling=sampling, policy_version=lambda: 0, timeout=_REPLY_TIMEOUT_S, **asked
        )
        self.store = self
        self.overlays: dict[str, dict[str, Any]] = {}
        self.usage: dict[str, dict[str, Any]] = defaultdict(Counter)
        self._context = context
        self._runner.uds_path = socket

    def sessions(self, name: str) -> Any:
        """The registry a rollout must use so that its container's key is that of ``name``."""
        from openenv.core.harness.capture.sessions import SessionRegistry

        registry = SessionRegistry()
        key = self.auth.issue_session_token(name)

        def create(session_id: None, **asked: Any) -> Any:
            self._playing[name] = registry.create(key, **asked)
            return self._playing[name]

        return SimpleNamespace(create=create, delete=lambda _key: self._playing.pop(name, None))

    def _left(self, episode: Any) -> int:
        return self._max_tokens

    async def accept_request(self, request: Any) -> Any:
        if request.url.query:
            raise _refused(403, "no query is allowed")
        call = await super().accept_request(request)
        if call.path != CHAT_PATH:
            return call
        from openenv.core.harness.capture.upstream import prepare_request

        overlay = self.overlays[call.turn.session_id]
        body = {**call.turn.request_body, **overlay["body"]}
        if overlay["text"]:
            text = overlay["text"]
            msgs = body["messages"]
            sys_i = next(
                (i for i, m in enumerate(msgs) if m.get("role") in ("system", "developer")), None
            )
            if sys_i is None:
                body["messages"] = [{"role": "system", "content": text}, *msgs]
            else:
                cur = msgs[sys_i].get("content")
                if isinstance(cur, list):
                    added: Any = [*cur, {"type": "text", "text": text}]
                elif not isinstance(cur, str) or not cur.strip():
                    added = text
                else:
                    added = cur if text in cur else f"{cur}\n\n{text}"
                body["messages"] = [
                    *msgs[:sys_i],
                    {**msgs[sys_i], "content": added},
                    *msgs[sys_i + 1 :],
                ]
        call.turn.request_body = body
        if self._context:
            texts = [body[k] for k in ("messages", "tools") if body.get(k) is not None]
            prompt = sum(len(json.dumps(t, separators=(",", ":"))) for t in texts) // 3 + 256
            body = {**body, "max_tokens": min(body["max_tokens"], max(64, self._context - prompt))}
        if self.level != "tokens":  # not every server knows these
            body = {k: v for k, v in body.items() if k not in ("return_token_ids", "logprobs")}
        call.body = json.dumps(prepare_request(dict(body), capture_level=self.level)).encode()
        return call

    async def _ask(self, call: Any, pool: Any) -> Any:
        """The reply, or one that ends the agent's loop: out of steps, or of context."""
        from openenv.core.harness.capture import server

        if call.path == MODELS_PATH:
            return await super()._ask(call, pool)
        session = self._playing[call.turn.session_id]
        if not session.over_budget:
            session.model_calls += 1
            answer = await super()._ask(call, pool)
            said = json.loads(answer.body)
            full = answer.status_code == 400 and "maximum context length" in str(said).lower()
            if not full and not server.context_window_ran_out(call.turn.request_body, said):
                return answer
            why = str(said)[:300] if full else "the reply reached the end of the context"
            session.findings.append(f"[WARN] context_budget_exhausted: {why}")
        session.budget_stop_count += 1
        return json_response(server._budget_stop_response(self.model))

    async def forward_request(self, call: Any, pool: Any) -> Any:
        from openenv.core.harness.capture import sse
        from openenv.core.harness.capture.detection import APIType

        answer = super().forward_request(call, pool)
        if not call.turn.streamed:
            return await answer
        return await sse.keepalive_response(
            answer, call.translated.kind if call.translated else APIType.OPENAI_CHAT
        )

    def flush(self, timeout_s: float = 0.0) -> bool:
        return True

    def enqueue_turn(self, turn: Any) -> bool:
        """Add one reply to its rollout's session."""
        from openenv.core.harness.capture import graph, server, validate

        session = self._playing.get(turn.session_id)
        if session is None:
            return False
        totals = self.usage[turn.session_id]
        if turn.status_code != 200:
            totals["error"] = f"HTTP {turn.status_code}: {turn.error[:400]}"
            return False
        asked = turn.request_body
        if server.context_window_ran_out(asked, turn.response_body):
            return False
        totals["output"] += turn.usage.get("completion_tokens", 0)
        totals["reasoning"] += turn.usage.get("reasoning_tokens", 0)
        msg = turn.response_body["choices"][0]["message"]
        prompt = turn.prompt_token_ids or []
        written = turn.completion_token_ids or []
        logprobs = [at.get("logprob") for at in (turn.logprobs or {}).get("content") or ()]
        if None in logprobs:
            logprobs = []
        ended = {"finish_reason": turn.finish_reason, "index": session.graph.stats()["n_turns"]}
        report = (
            validate.check_turn(prompt, written, logprobs or None, **ended)
            if self.level == "tokens"
            else validate.check_turn_eval(msg, **ended)
        )
        session.findings += map(str, report.findings)
        session.last_turn_at = time.time()
        session.graph.add_turn(
            graph.TurnNode(
                node_id=uuid.uuid4().hex[:12],
                prompt_ids=prompt,
                sampled_ids=written,
                sampled_logprobs=logprobs if report.ok and logprobs else None,
                model=turn.model,
                finish_reason=turn.finish_reason,
                system_digest=server._system_digest(asked["messages"]),
                n_tools=len(asked.get("tools") or ()),
                request_messages=asked["messages"],
                request_tools=asked.get("tools"),
                sampling_params={k: asked[k] for k in server.SAMPLING_KEYS if k in asked},
                response_message=msg,
            )
        )
        return True


_THINKING = {"off": False, "none": False, "on": True}
_EFFORTS = ("low", "medium", "high", "xhigh")


class RolloutsStopped(RuntimeError):
    """The run was cancelled or is being shut down: no rollout of this batch counts."""


def _name(text: str, limit: int = 40) -> str:
    return slug_name(text, limit, "item", sep="_")


def _requested(request: RolloutRequest) -> dict[str, Any]:
    """The seed and reasoning ``request`` wants every model call to carry."""
    asked: dict[str, Any] = {} if request.seed is None else {"seed": int(request.seed)}
    effort = str(request.harness.reasoning_effort or "").strip().lower()
    if effort in _THINKING:
        asked["chat_template_kwargs"] = {"enable_thinking": _THINKING[effort]}
    elif effort in _EFFORTS:
        asked["reasoning_effort"] = effort
    elif effort:
        raise ActuatorRefusal(f"Unsupported reasoning_effort {effort!r}.")
    return asked


def _result(
    request: RolloutRequest,
    raw: Any,
    *,
    raised: Sequence[str],
    usage: dict[str, Any],
    trace: Path | None,
) -> RolloutResult:
    """OpenEnv's result as ours: who is to blame for a failure decides whether it counts."""
    turns: list[RolloutTurn] = []
    before = 0
    for turn in raw.turns:
        read = len(turn.prompt_token_ids)
        turns.append(
            RolloutTurn(
                turn.turn,
                tuple(turn.prompt_token_ids),
                tuple(turn.completion_token_ids),
                tuple(turn.per_token_logps),
                tuple(turn.tool_calls),
                turn.text,
                compacted=0 < read < before,
            )
        )
        before = read or before
    findings = [finding.lower() for finding in raw.findings]
    written = sum(len(turn.output_ids) for turn in turns) or raw.n_trainable_tokens
    reward = None if raw.reward is None or not math.isfinite(raw.reward) else float(raw.reward)
    timed_out = error = None
    if "VerifierTimeoutError" in raised:
        timed_out = "verifier"
        reward = 0.0
    elif "AgentTimeoutError" in raised and reward is not None:
        timed_out = "agent"
    elif not raw.ok or reward is None:
        kind = f"{raw.exception_type}: " if raw.exception_type else ""
        error = f"{kind}{raw.error}" if raw.error else "verifier produced no reward"
        reward = 0.0
    elif not turns and "error" in usage:
        error = f"the model server answered none of its calls ({usage['error']})"
        reward = 0.0
    return RolloutResult(
        task_id=request.task_id,
        group_id=request.group_id,
        attempt_idx=request.attempt_idx,
        harness_name=request.harness.name,
        ok=timed_out is None and error is None,
        reward=reward,
        correctness=reward,
        n_tool_calls=sum(len(turn.tool_calls) for turn in turns),
        output_tokens=written or usage.get("output", 0),
        reasoning_tokens=usage.get("reasoning", 0),
        wall_s=raw.wall_s,
        turns=tuple(turns),
        infra_error=error,
        compaction_count=max(
            sum(turn.compacted for turn in turns), sum("compact" in f for f in findings)
        ),
        turn_mismatch=max(
            sum("mismatch" in f for f in findings), int(raw.atif.upper() == "MISMATCH")
        ),
        final_text=next((turn.assistant_text for turn in turns[::-1] if turn.assistant_text), ""),
        atif_path=trace,
        timed_out=timed_out,
    )


class RolloutSession:
    """The folder, network, relay and guard that rollouts share, and the rollouts playing now."""

    def __init__(self, bridge: HarborOpenEnvBridge, name: str | None) -> None:
        self.bridge = bridge
        self.id = name or f"{bridge.run_id[:48]}-{secrets.token_hex(4)}"
        self.keeps_trials = bridge.trials_dir is not None
        if bridge.trials_dir is not None:
            self.folder = ensure_secure_dir(bridge.trials_dir) / self.id
            self.folder.mkdir(mode=0o700)
        else:
            self.folder = stage_trials_dir(self.id)
        self.network = f"actuator-{self.id}"
        self.relay_dir = Path(tempfile.mkdtemp(prefix="actuator-relay-"))  # made with mode 0700
        self.proxy: RolloutProxy | None = None
        self.url = ""
        self._slots = asyncio.Semaphore(bridge.max_concurrent_containers)
        self._numbers = itertools.count()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running: set[asyncio.Task[RolloutResult]] = set()

    def start(self, first: RolloutRequest) -> None:
        """Open the network and serve the capture proxy into it, for rollouts like ``first``."""
        _refuse_container_runs()
        # Harbor logs every command at DEBUG; each trial's log keeps them, a terminal need not
        logging.getLogger("harbor.utils.logger").propagate = False
        ensure_network_isolation_probe()
        create_run_network(self.id)
        model = first.model_name or first.harness.model
        context = served_context_length(first.llm_url, model)
        limit = self.bridge.max_output_tokens
        self.proxy = RolloutProxy(
            openenv_llm_url(first.guard_url or first.llm_url).removesuffix("/v1"),
            socket=self.relay_dir / RELAY_SOCKET,
            level="tokens" if first.capture_tokens else "text",
            context=context,
            model=model,
            max_completion_tokens=min(limit, max(256, context // 2)) if context else limit,
            run_id=self.bridge.run_id,
        )
        self.proxy.start()
        self.url = start_relay(self.id, self.network, self.relay_dir / RELAY_SOCKET)

    def close(self) -> None:
        """Remove everything the session started. Every step runs even when one fails."""
        steps: list[Callable[[], Any]] = [
            lambda: cleanup_run_containers(self.id, self.folder),
            lambda: shutil.rmtree(self.relay_dir, ignore_errors=True),
            lambda: shutil.rmtree(
                self.folder / "tasks" if self.keeps_trials else self.folder, ignore_errors=True
            ),
        ]
        if self.proxy is not None:
            steps.insert(0, self.proxy.stop)
        for step in steps:
            try:
                step()
            except (ActuatorRefusal, OSError, RuntimeError) as exc:
                logger.warning("Cleaning up rollout session %s: %s", self.id, exc)

    def cancel(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            for task in list(self._running):
                self._loop.call_soon_threadsafe(task.cancel)

    async def play_all(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        try:
            return await asyncio.gather(*map(self.play, requests))
        finally:
            await self.settle()

    async def play(self, request: RolloutRequest) -> RolloutResult:
        """Play one rollout, once a container is free for it, until it ends or is cancelled."""
        self._loop = asyncio.get_running_loop()
        task = asyncio.create_task(self._play(request))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return await task

    async def settle(self) -> None:
        """End the rollouts still playing, before the event loop they play in ends."""
        left = list(self._running)
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        if self.bridge.cancelled:  # docker commands left running must end before their loop
            await asyncio.to_thread(cleanup_run_containers, self.id, self.folder)
            await asyncio.sleep(0.1)

    async def _play(self, request: RolloutRequest) -> RolloutResult:
        async with self._slots:
            self.bridge.check_running()
            if self.bridge.on_rollout_start is not None:
                self.bridge.on_rollout_start()
            result = await self._rollout(next(self._numbers), request)
        if self.bridge.on_rollout_complete is not None:
            self.bridge.on_rollout_complete(result)
        return result

    async def _rollout(self, number: int, request: RolloutRequest) -> RolloutResult:
        from openenv.harbor.rollout import run_rollout

        harness = request.harness
        model = request.model_name or harness.model
        proxy = self.proxy
        assert proxy is not None
        name = _name(f"{number}-{request.task_id}", 44) + f"-a{request.attempt_idx}"
        token = proxy.auth.issue_session_token(name)
        patch = text = None
        if request.harness_patch_dir is not None:
            patch, text = read_harness_patch(request.harness_patch_dir)
        # the model too is a rollout's own: a run trains on while its rollouts play
        proxy.overlays[name] = {"text": text, "body": {"model": model, **_requested(request)}}
        image, agent = self.bridge.harness_image(request)
        overlay = write_secure_json(
            self.folder / f"actuator-hardening-{name}.json",
            build_hardened_compose_overlay(
                harness, run_id=self.id, run_network=self.network, harness_patch_dir=patch
            ),
        )
        raised: list[str] = []
        refusals: list[ActuatorRefusal] = []

        def check(trial: Any) -> None:
            """Refuse a trial whose agent can reach anything but the relay."""
            from harbor.models.task.config import normalize_allowed_hosts

            record = trial._record_exception

            def seen(exc: BaseException) -> None:  # Harbor itself keeps only the first
                raised.append(type(exc).__name__)
                record(exc)

            trial._record_exception = seen
            trial.config.agent.extra_allowed_hosts = normalize_allowed_hosts([RELAY_ALIAS])
            try:
                verify_trial_network_policy(trial, agent_hosts=[RELAY_ALIAS])
            except (SandboxSecurityError, HarborPolicyUnavailable) as exc:
                refusals.append(exc)
                raise

        started = time.monotonic()
        try:
            with scrub_host_llm_env(keep=harness.allow_task_env):
                raw = await run_rollout(
                    task_dir=self._staged(request.task_dir, image),
                    harness=agent,
                    sandbox=harness.sandbox,
                    registry=proxy.sessions(name),
                    intercept_url=self.url,
                    local_intercept_url=proxy.url,
                    model=model,
                    trials_dir=self.folder,
                    dataset=harness.dataset,
                    agent_timeout_sec=harness.agent_timeout_sec,
                    agent_step_limit=harness.agent_step_limit,
                    capture_level="tokens" if request.capture_tokens else "text",
                    on_trial_created=check,
                    environment_kwargs={
                        "extra_docker_compose": [str(overlay)],
                        "override_memory_mb": int(harness.memory_mb),
                        "persistent_env": build_container_env(
                            harness, proxy_url=self.url, traj_token=token, harness_patch_dir=patch
                        ),
                    },
                )
        finally:
            proxy.overlays.pop(name, None)
            usage = proxy.usage.pop(name, {})
        if refusals:
            raise refusals[0]
        if "supervisor is shutting down" in (raw.error or ""):
            raise RolloutsStopped(raw.error)
        self.bridge.check_running()
        raw.wall_s = raw.wall_s or round(time.monotonic() - started, 3)
        if raw.exception_type and raw.exception_type not in raised:
            raised.append(raw.exception_type)
        trace = self._trace(request, raw, raised, token)
        return _result(request, raw, raised=raised, usage=usage, trace=trace)

    def _staged(self, task: Path, image: str | None) -> Path:
        """The session's own offline copy of a task, on the image that already holds the harness."""
        task = Path(task).resolve()
        key = hashlib.sha256(f"{task}\0{image or ''}".encode()).hexdigest()[:16]
        copy = self.folder / "tasks" / key / task.name
        return copy if copy.is_dir() else stage_isolated_task(task, copy, docker_image=image)

    def _trace(
        self, request: RolloutRequest, raw: Any, raised: list[str], token: str
    ) -> Path | None:
        if self.bridge.trace_dir is None:
            return None
        said = {
            "task_id": request.task_id,
            "group_id": request.group_id,
            "attempt_idx": request.attempt_idx,
            "harness": request.harness.name,
            "ok": raw.ok,
            "reward": raw.reward,
            "error": raw.error,
            "harbor_exceptions": raised,
        }
        fname = f"{_name(request.task_id, 48)}-{_name(request.group_id, 48)}-a{request.attempt_idx}-{secrets.token_hex(4)}.json"
        return write_sanitized_trace(
            self.bridge.trace_dir / fname,
            headers={},
            body_text=json.dumps(said, sort_keys=True),
            metadata={"run_id": self.bridge.run_id, "task_id": request.task_id},
            extra_secrets=(self.proxy.auth.bearer_token, token),
        )


class HarborOpenEnvBridge:
    """Runs batches of rollouts and reports each as a :class:`RolloutResult`.

    ``on_rollout_start`` is called as each rollout's container is about to be made, and
    ``on_rollout_complete`` with every result as it arrives.
    """

    def __init__(
        self,
        *,
        run_id: str | None = None,
        trials_dir: Path | None = None,
        trace_dir: Path | None = None,
        max_output_tokens: int = 2048,
        max_concurrent_containers: int = 1,
    ) -> None:
        self.run_id = f"run-{secrets.token_hex(8)}" if run_id is None else run_id
        if not _SAFE_PART.fullmatch(self.run_id):
            raise ValueError(f"invalid run_id {run_id!r}")
        self.trials_dir = trials_dir
        self.trace_dir = trace_dir
        self.max_output_tokens = max_output_tokens
        self.max_concurrent_containers = max(1, max_concurrent_containers)
        self.on_rollout_start: Callable[[], None] | None = None
        self.on_rollout_complete: Callable[[RolloutResult], None] | None = None
        self._images: dict[tuple[Path, str], Any] = {}
        self._cancelled = threading.Event()
        self._sessions: list[RolloutSession] = []

    @property
    def harness_images(self) -> list[dict[str, Any]]:
        """The images harnesses were installed into, for the receipt."""
        return list({made.image: made.to_dict() for made in self._images.values() if made}.values())

    def harness_image(self, request: RolloutRequest) -> tuple[str | None, str]:
        """The task image that already holds the request's harness, and what Harbor calls it there."""
        from actuator.adapters.trl import harbor_prebake as _bake

        name = request.harness.name
        key = (Path(request.task_dir), name)
        if key not in self._images:
            made = None
            if _bake.harness_install_class(name) is not None:
                version = resolve_harness_version(name, request.harness.version)
                if version is None:
                    raise _bake.HarnessImageError(f"No release is pinned for harness {name!r}.")
                made = _bake.ensure_harness_image(*key, version, container_env=CONTAINER_ENV)
            self._images[key] = made
        made = self._images[key]
        if made is None:  # the harness runs on this machine, outside the container
            return None, name
        return made.image, _bake.prebaked_harness_name(name, made.version)

    def request_cancel(self) -> None:
        self._cancelled.set()
        for session in list(self._sessions):
            session.cancel()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check_running(self) -> None:
        if self.cancelled:
            raise RolloutsStopped("The rollouts were cancelled.")

    @contextlib.contextmanager
    def session(
        self, requests: Sequence[RolloutRequest], name: str | None = None
    ) -> Iterator[RolloutSession]:
        """What ``requests``, once checked, play in; ``name`` labels everything it starts."""
        for request in requests:
            assert_task_sandbox_safe(
                request.task_dir, allow_task_env=request.harness.allow_task_env
            )
            _requested(request)
        with stops_on_sigterm():
            self.check_running()
            session = RolloutSession(self, name)
            self._sessions.append(session)
            try:
                session.start(requests[0])
                yield session
            finally:
                with contextlib.suppress(ValueError):
                    self._sessions.remove(session)
                session.close()
                from openenv.harbor.supervisor import get_supervisor

                sup = get_supervisor()
                cl = sup._cleanup
                if cl is not None and cl.done() and not cl.cancelled() and cl.exception():
                    sup._cleanup = None
                    raise cl.exception()
                if sup._handling and threading.current_thread() is threading.main_thread():
                    sup._chain(signal.SIGTERM)

    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        requests = list(requests)
        if not requests:
            return []
        with self.session(requests) as session:
            for request in requests:  # installs run before any rollout's clock starts
                self.harness_image(request)
            return run_async(session.play_all(requests))
