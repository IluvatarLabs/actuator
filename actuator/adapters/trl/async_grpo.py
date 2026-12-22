"""GRPO on TRL's own trainer (1-GPU colocated fast path) and decoupled async agentic RL.

Re-exports all public GRPO trainers, off-policy loss primitives, and rollout contracts while
hosting :class:`AsyncVLLMInferenceClient`, :class:`AsyncRolloutOrchestrator`, and
:class:`SingleGpuHarnessGRPOTrainer`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from accelerate.utils import is_peft_model
from transformers import Trainer
from transformers.trainer_utils import TrainOutput

from actuator.adapters.trl._async_grpo_colocate import (
    ActuatorGRPOTrainer,
    _FoldingGeneration,
    _fold_layers,
    _folded,
    _keeps_whole_weights,
    _positive,
    _positive_count,
    _random,
    _routed,
    _trl_single_turn_returns_sampling_mask,
    _unfoldable,
)
from actuator.adapters.trl._async_grpo_harness import (
    HarnessHealthCallback,
    _build_harness_training_sequences_with_stats,
    _extract_harness_backbone_and_head,
    _harness_sequence_logps,
    _init_harness_adapter_model,
    _run_harness_grpo_update,
    _run_harness_train_loop,
)
from actuator.adapters.trl._async_grpo_loss import (
    OffPolicyLossConfig,
    _capped_importance_ratio,
    _collate_trajectories,
    _huber_k3_loss,
    _make_dummy_sync_microbatch,
    _mismatch_kl,
    _reference_adapter_context,
    _slice_subbatch,
    _trim_pad_columns,
    compute_off_policy_loss,
    pack_dynamic_microbatches,
    sync_microbatch_chunk_count,
)
from actuator.adapters.trl._async_grpo_orchestrator import (
    AdvRangeGate,
    AsyncOrchestratorConfig,
    OrchestratorMetrics,
    PolicyVersionTracker,
    _collect_batch_impl,
    _resolve_token_roles,
    _run_agent_episode_impl,
    _run_group_impl,
    _run_single_episode_impl,
    _score_group_with_rewards_impl,
    _stitch_trajectory_with_roles,
    assign_segment_token_weights,
    compute_group_advantages,
    min_fresh_version,
)
from actuator.adapters.trl._async_grpo_train import (
    ROLLOUTS_FILE,
    AsyncAgenticGRPOTrainer,
    _files_sha256,
    _WeightSyncJoinCallback,
)
from actuator.adapters.trl._grpo_shared import (
    GenerateFn,
    GenerationOutput,
    RolloutBatch,
    Trajectory,
    TurnSegment,
    _encode_no_special,
    _episode_buckets,
    _is_valid_episode,
    _normalize_messages,
    _parse_vllm_choice,
    _special_token_ids,
    _tokenize_observation,
    _tokenize_prompt,
    save_active_adapter_only,
)
from actuator.adapters.trl.rl_stability import apply_cache_salt
from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import RolloutEnvironment

if TYPE_CHECKING:
    from actuator.adapters.trl.tito_proxy import ExternalAgentTitoProxy

logger = logging.getLogger(__name__)

__all__ = [
    "ActuatorGRPOTrainer",
    "AdvRangeGate",
    "AsyncAgenticGRPOTrainer",
    "AsyncOrchestratorConfig",
    "AsyncRolloutOrchestrator",
    "AsyncVLLMInferenceClient",
    "GenerationOutput",
    "HarnessHealthCallback",
    "OffPolicyLossConfig",
    "OrchestratorMetrics",
    "PolicyVersionTracker",
    "RolloutBatch",
    "SingleGpuHarnessGRPOTrainer",
    "Trajectory",
    "TurnSegment",
    "assign_segment_token_weights",
    "compute_group_advantages",
    "compute_off_policy_loss",
    "min_fresh_version",
    "pack_dynamic_microbatches",
    "sync_microbatch_chunk_count",
]

# Keep compatibility re-exports visibly referenced for static analysis.
_COMPAT_REEXPORTS = (
    ROLLOUTS_FILE,
    _FoldingGeneration,
    _WeightSyncJoinCallback,
    _capped_importance_ratio,
    _collate_trajectories,
    _encode_no_special,
    _episode_buckets,
    _extract_harness_backbone_and_head,
    _files_sha256,
    _fold_layers,
    _folded,
    _harness_sequence_logps,
    _huber_k3_loss,
    _is_valid_episode,
    _keeps_whole_weights,
    _make_dummy_sync_microbatch,
    _mismatch_kl,
    _normalize_messages,
    _positive,
    _positive_count,
    _random,
    _reference_adapter_context,
    _resolve_token_roles,
    _routed,
    _slice_subbatch,
    _special_token_ids,
    _stitch_trajectory_with_roles,
    _tokenize_observation,
    _tokenize_prompt,
    _trim_pad_columns,
    _trl_single_turn_returns_sampling_mask,
    _unfoldable,
    is_peft_model,
)


class AsyncVLLMInferenceClient:
    """Async HTTP client for a vLLM OpenAI-compatible inference server (stdlib HTTP)."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        tokenizer: Any = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.tokenizer = tokenizer
        self._generate_fn = generate_fn
        self._resolved_model: str | None = model
        self._model_lock = threading.Lock()
        self._cache_salt_supported = True

    def set_model(self, model_name: str) -> None:
        name = str(model_name).strip()
        if not name:
            raise ValueError("model_name must be a non-empty string")
        with self._model_lock:
            self.model = name
            self._resolved_model = name

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _resolve_model_sync(self) -> str:
        with self._model_lock:
            if self._resolved_model:
                return self._resolved_model
        req = urllib.request.Request(
            f"{self.base_url}/v1/models", headers=self._headers(), method="GET"
        )
        with urllib.request.urlopen(req, timeout=min(self.timeout, 15.0)) as resp:
            entries = json.loads(resp.read().decode("utf-8")).get("data") or []
        if not entries:
            raise RuntimeError(f"vLLM server at {self.base_url} reported no loaded models")
        resolved = str(entries[0]["id"])
        with self._model_lock:
            if self._resolved_model is None:
                self._resolved_model = resolved
            return self._resolved_model

    def _post_completions_sync(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/v1/completions"
        send_payload: Mapping[str, Any] = (
            {k: v for k, v in payload.items() if k != "cache_salt"}
            if ("cache_salt" in payload and not self._cache_salt_supported)
            else payload
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(send_payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422) and "cache_salt" in send_payload:
                with self._model_lock:
                    first = self._cache_salt_supported
                    self._cache_salt_supported = False
                if first:
                    logger.warning(
                        (
                            "vLLM server at %s rejected cache_salt (HTTP %d); disabling "
                            "cache_salt and retrying."
                        ),
                        self.base_url,
                        exc.code,
                    )
                fallback = {k: v for k, v in send_payload.items() if k != "cache_salt"}
                retry_req = urllib.request.Request(
                    url,
                    data=json.dumps(fallback).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                with urllib.request.urlopen(retry_req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            raise

    async def generate(
        self,
        prompt_token_ids: Sequence[int],
        *,
        n: int = 1,
        max_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        stop: Sequence[str] | None = None,
        cache_salt: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> list[GenerationOutput]:
        if self._generate_fn is not None:
            return await self._generate_fn(
                list(prompt_token_ids),
                n=n,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=list(stop) if stop else None,
            )
        model = await asyncio.to_thread(self._resolve_model_sync)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": list(prompt_token_ids),
            "n": int(n),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if min_p and min_p > 0.0:
            payload["min_p"] = float(min_p)
        if stop:
            payload["stop"] = list(stop)
        if cache_salt is not None and self._cache_salt_supported:
            payload["cache_salt"] = str(cache_salt)
        if extra_body:
            payload.update(extra_body)
        response = await asyncio.to_thread(self._post_completions_sync, payload)
        return [
            _parse_vllm_choice(choice, prompt_token_ids, tokenizer=self.tokenizer)
            for choice in (response.get("choices") or ())
        ]


class AsyncRolloutOrchestrator:
    """Decoupled ``asyncio`` multi-turn rollout orchestrator with AdvRangeGate & bounded staleness."""

    def __init__(
        self,
        *,
        config: AsyncOrchestratorConfig,
        tokenizer: Any,
        prompt_rows: Sequence[Mapping[str, Any]],
        inference_client: AsyncVLLMInferenceClient | None = None,
        reward_funcs: Sequence[Callable[..., Any]] | None = None,
        reward_weights: Sequence[float] | None = None,
        environment: RolloutEnvironment | None = None,
        env_reward_transform: Any | None = None,
        tools: Sequence[Callable[..., Any]] | None = None,
        rollout_func: Callable[..., Any] | None = None,
        version_tracker: PolicyVersionTracker | None = None,
        run_id: str | None = None,
    ) -> None:
        self.config = config
        self.run_id = (
            str(run_id).strip()
            if (run_id is not None and str(run_id).strip())
            else f"grpo-{uuid.uuid4().hex[:12]}"
        )
        self.tokenizer = tokenizer
        self.prompt_rows = [dict(row) for row in prompt_rows]
        if not self.prompt_rows:
            raise ValueError("AsyncRolloutOrchestrator requires at least one prompt row")
        self.client = inference_client or AsyncVLLMInferenceClient(
            config.vllm_base_url,
            model=config.model_name,
            timeout=config.request_timeout,
            tokenizer=tokenizer,
        )
        self.reward_funcs = list(reward_funcs or ())
        self.reward_weights = (
            [float(w) for w in reward_weights]
            if reward_weights is not None
            else [1.0] * len(self.reward_funcs)
        )
        self.environment = environment
        self.env_reward_transform = env_reward_transform
        self.tools = {fn.__name__: fn for fn in (tools or ())}
        self.rollout_func = rollout_func
        self.version_tracker = version_tracker or PolicyVersionTracker(0)
        self.adv_gate = config.adv_gate
        self.metrics = OrchestratorMetrics()
        self.agent_proxy: ExternalAgentTitoProxy | None = None

        self._row_cursor = 0
        self._cursor_lock = threading.Lock()
        self._ready_queue: queue.Queue[RolloutBatch] = queue.Queue(
            maxsize=max(1, config.queue_maxsize)
        )
        self._stop_event = threading.Event()
        self._sync_pause_event = threading.Event()
        self._sync_pause_event.set()
        self._inflight_cond = threading.Condition()
        self._inflight_generates = 0
        self._worker_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _next_prompt_row(self) -> dict[str, Any]:
        with self._cursor_lock:
            row = self.prompt_rows[self._row_cursor % len(self.prompt_rows)]
            self._row_cursor += 1
            return dict(row)

    def notify_policy_version(self, new_version: int) -> int:
        version = self.version_tracker.advance(new_version)
        self._sweep_ready_queue()
        return version

    def _sweep_ready_queue(self) -> int:
        kept: list[RolloutBatch] = []
        dropped = 0
        while True:
            try:
                batch = self._ready_queue.get_nowait()
            except queue.Empty:
                break
            if self.version_tracker.is_stale(
                batch.min_policy_version(), self.config.max_off_policy_steps
            ):
                dropped += 1
            else:
                kept.append(batch)
        for batch in kept:
            try:
                self._ready_queue.put_nowait(batch)
            except queue.Full:
                break
        if dropped:
            with self.metrics._lock:
                self.metrics.groups_dropped_stale += dropped * self.config.groups_per_batch
        return dropped

    @contextmanager
    def pause_for_weight_sync(self) -> Iterator[None]:
        with self._inflight_cond:
            self._sync_pause_event.clear()
            deadline = time.monotonic() + self.config.request_timeout
            while self._inflight_generates > 0 and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "Timed out waiting for %d in-flight generation(s) before weight sync.",
                        self._inflight_generates,
                    )
                    break
                self._inflight_cond.wait(timeout=remaining)
        try:
            yield
        finally:
            with self._inflight_cond:
                self._sync_pause_event.set()
                self._inflight_cond.notify_all()

    async def _wait_sync_clear(self) -> bool:
        deadline = time.monotonic() + self.config.request_timeout
        while not self._sync_pause_event.is_set() and not self._stop_event.is_set():
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.005)
        return self._sync_pause_event.is_set() and not self._stop_event.is_set()

    def _try_acquire_generate_slot(self) -> bool:
        with self._inflight_cond:
            if not self._sync_pause_event.is_set() or self._stop_event.is_set():
                return False
            self._inflight_generates += 1
            return True

    def wait_generate_slot(self) -> bool:
        deadline = time.monotonic() + self.config.request_timeout
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            if self._try_acquire_generate_slot():
                return True
            time.sleep(0.005)
        return False

    def _release_generate_slot_sync(self) -> None:
        with self._inflight_cond:
            self._inflight_generates = max(0, self._inflight_generates - 1)
            if self._inflight_generates == 0:
                self._inflight_cond.notify_all()

    async def _generate_guarded(self, *args: Any, **kwargs: Any) -> list[GenerationOutput]:
        deadline = time.monotonic() + self.config.request_timeout
        acquired = False
        while not acquired:
            if self._stop_event.is_set() or time.monotonic() >= deadline:
                return []
            if self._try_acquire_generate_slot():
                acquired = True
                break
            await asyncio.sleep(0.005)
        try:
            call_kwargs = (
                apply_cache_salt(
                    kwargs, run_id=self.run_id, policy_version=self.version_tracker.version
                )
                if kwargs.get("cache_salt") is None
                else kwargs
            )
            return await self.client.generate(*args, **call_kwargs)
        finally:
            if acquired:
                self._release_generate_slot_sync()

    async def _run_single_episode(
        self, row: Mapping[str, Any], prompt_id: str, sem: asyncio.Semaphore
    ) -> list[Trajectory]:
        return await _run_single_episode_impl(self, row, prompt_id, sem)

    async def _run_agent_episode(
        self, row: Mapping[str, Any], prompt_id: str, sem: asyncio.Semaphore
    ) -> list[Trajectory]:
        return await _run_agent_episode_impl(self, row, prompt_id, sem)

    async def _score_group_with_rewards(
        self, row: Mapping[str, Any], group: list[Trajectory]
    ) -> None:
        await _score_group_with_rewards_impl(self, row, group)

    async def _run_group(self, row: Mapping[str, Any], sem: asyncio.Semaphore) -> list[Trajectory]:
        return await _run_group_impl(self, row, sem)

    async def collect_batch(self) -> RolloutBatch:
        return await _collect_batch_impl(self)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_error = None
        self._thread = threading.Thread(
            target=self._run_background_loop, name="actuator-async-rl-orchestrator", daemon=True
        )
        self._thread.start()

    def _run_background_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._producer_loop())
        except BaseException as exc:
            self._worker_error = exc
        finally:
            try:
                loop.close()
            except Exception as exc:
                logger.debug("Orchestrator event loop close error: %s", exc)
            self._loop = None

    async def _producer_loop(self) -> None:
        while not self._stop_event.is_set():
            batch = await self.collect_batch()
            if self._stop_event.is_set():
                break
            while not self._stop_event.is_set():
                if self.version_tracker.is_stale(
                    batch.min_policy_version(), self.config.max_off_policy_steps
                ):
                    with self.metrics._lock:
                        self.metrics.groups_dropped_stale += self.config.groups_per_batch
                    break
                try:
                    self._ready_queue.put(batch, timeout=0.1)
                    break
                except queue.Full:
                    await asyncio.sleep(0.02)

    def take_batch(self, *, timeout: float | None = None) -> RolloutBatch:
        if self._thread is None or not self._thread.is_alive():
            if self._worker_error is not None:
                raise self._worker_error
            self.start()
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while True:
            if self._worker_error is not None:
                raise self._worker_error
            self._sweep_ready_queue()
            wait_s = 0.25 if deadline is None else max(0.01, min(0.25, deadline - time.monotonic()))
            try:
                batch = self._ready_queue.get(timeout=wait_s)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for async rollout batch") from None
                continue
            if self.version_tracker.is_stale(
                batch.min_policy_version(), self.config.max_off_policy_steps
            ):
                with self.metrics._lock:
                    self.metrics.groups_dropped_stale += self.config.groups_per_batch
                continue
            return batch

    def stop(self, *, timeout: float = 5.0) -> None:
        with self._inflight_cond:
            self._stop_event.set()
            self._sync_pause_event.set()
            self._inflight_cond.notify_all()
        while True:
            try:
                self._ready_queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


class SingleGpuHarnessGRPOTrainer(Trainer):
    """Single-GPU sleep/wake GRPO trainer for loop-owning external harnesses."""

    def __init__(
        self,
        *,
        model: Any,
        args: Any,
        processing_class: Any,
        bridge: Any,
        task_dirs: Sequence[Any],
        targets: Sequence[Any],
        base_model_name: str,
        vllm_base_url: str | None = None,
        vllm_lora_name: str = "actuator-harness",
        sleep_level: int = 1,
        num_generations: int = 4,
        beta: float = 0.0,
        token_weight_mode: str = "uniform",
        efficiency_shaper: Any | None = None,
        family_tool_budgets: Mapping[str, float] | None = None,
        guard_enabled: bool = False,
        guard_plugins: Sequence[str] = (),
        health_monitor: Any | None = None,
        harness_patch_dir: Any | None = None,
        init_adapter_path: Any | None = None,
        peft_config: Any | None = None,
        chunk_size: int = 1024,
        max_model_len: int = 16384,
        max_lora_rank: int = 32,
        gpu_memory_utilization: float = 0.85,
        coordinator: Any | None = None,
        graceful_abstention: bool = False,
        max_importance_ratio: float | None = None,
    ) -> None:
        from actuator.adapters.trl.grpo_health import GrpoHealthMonitor

        if not task_dirs:
            raise ValueError("SingleGpuHarnessGRPOTrainer requires at least one task directory")
        if not targets:
            raise ValueError("SingleGpuHarnessGRPOTrainer requires at least one HarnessTarget")
        self._refuse_if_resume(getattr(args, "resume_from_checkpoint", None))
        model, resolved_init = _init_harness_adapter_model(
            model, init_adapter_path, peft_config, beta
        )
        super().__init__(model=model, args=args, processing_class=processing_class)

        self.bridge = bridge
        self.task_dirs = [Path(p) for p in task_dirs]
        self.targets_by_name = {str(t.name): t for t in targets}
        self.harness_order = tuple(self.targets_by_name.keys())
        self.base_model_name = str(base_model_name)
        self.vllm_base_url = str(vllm_base_url).rstrip("/") if vllm_base_url else None
        self.vllm_lora_name = str(vllm_lora_name).strip() or "actuator-harness"
        self.sleep_level = int(sleep_level)
        self.num_generations = max(2, int(num_generations))
        self.beta = float(beta)
        self.token_weight_mode = str(token_weight_mode or "uniform").strip().lower()
        self.efficiency_shaper = efficiency_shaper
        self.family_tool_budgets = dict(family_tool_budgets or {})
        self.guard_enabled = bool(guard_enabled)
        self.guard_plugins = tuple(guard_plugins)
        self.health_monitor = health_monitor or GrpoHealthMonitor()
        self.harness_patch_dir = Path(harness_patch_dir) if harness_patch_dir else None
        self.init_adapter_path = resolved_init
        self.chunk_size = max(1, int(chunk_size))
        self.max_model_len = max(256, int(max_model_len))
        self.max_lora_rank = max(8, int(max_lora_rank))
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.graceful_abstention = bool(graceful_abstention)
        self.temperature = float(getattr(args, "temperature", 1.0) or 1.0)
        self.clip_eps = float(getattr(args, "epsilon", 0.2) or 0.2)
        raw_cap = (
            max_importance_ratio
            if max_importance_ratio is not None
            else (
                getattr(args, "delta", None)
                or getattr(args, "vllm_importance_sampling_cap", None)
                or getattr(args, "vllm_importance_sampling_clip_max", None)
            )
        )
        self.max_importance_ratio = (
            max(1.0, float(raw_cap)) if (raw_cap is not None and float(raw_cap) > 0.0) else 10.0
        )
        self.max_completion_length = max(
            1, int(getattr(args, "max_completion_length", 1024) or 1024)
        )
        self._coordinator = coordinator
        self._owns_vllm_server = False
        self._guard_server = None
        self._group_seq = self._tokens_seen = 0

    def guard_proxy_stats(self) -> dict[str, Any] | None:
        return self._guard_server.stats() if self._guard_server is not None else None

    def _get_coordinator(self) -> Any:
        if self._coordinator is not None:
            return self._coordinator
        from actuator.adapters.trl.harness_grpo import (
            SingleGpuSleepWakeCoordinator,
            SleepWakeConfig,
        )

        cfg = SleepWakeConfig(
            vllm_base_url=self.vllm_base_url or "http://127.0.0.1:0",
            lora_name=self.vllm_lora_name,
            lora_dir=Path(self.args.output_dir) / "_vllm_lora",
            sleep_level=self.sleep_level,
        )
        self._coordinator = SingleGpuSleepWakeCoordinator(cfg)
        return self._coordinator

    def _ensure_vllm_server(self, coordinator: Any) -> str:
        if coordinator.health_check():
            self.vllm_base_url = coordinator.base_url
            return coordinator.base_url
        url = coordinator.start_server(
            self.base_model_name,
            max_model_len=self.max_model_len,
            max_lora_rank=self.max_lora_rank,
            gpu_memory_utilization=self.gpu_memory_utilization,
        )
        self._owns_vllm_server = True
        self.vllm_base_url = url
        return url

    def _save_lora_dir(self, target_dir: Any) -> Any:
        return save_active_adapter_only(self.accelerator.unwrap_model(self.model), target_dir)

    def _build_training_sequences_with_stats(
        self,
        normalized: Sequence[Any],
        rewards: Sequence[float],
        advantages: Sequence[float],
        group_id: str,
        *,
        record_drops_in_monitor: bool = False,
    ) -> tuple[list[tuple[list[int], list[int], list[float], float]], int, int]:
        return _build_harness_training_sequences_with_stats(
            self,
            normalized,
            rewards,
            advantages,
            group_id,
            record_drops_in_monitor=record_drops_in_monitor,
        )

    def _build_training_sequences(
        self,
        normalized: Sequence[Any],
        rewards: Sequence[float],
        advantages: Sequence[float],
        group_id: str,
    ) -> list[tuple[list[int], list[int], list[float], float]]:
        seqs, dropped, eligible = self._build_training_sequences_with_stats(
            normalized, rewards, advantages, group_id, record_drops_in_monitor=True
        )
        if eligible > 0 and (dropped / eligible) > 0.5:
            raise RuntimeError(
                f"Dropped {dropped}/{eligible} ({100.0 * dropped / eligible:.1f}%) episodes in group {group_id!r} "
                "due to missing or mismatched per-token logprobs; refusing to fabricate 0.0 logprobs."
            )
        return seqs

    def _run_grpo_update(
        self, group_bundles: Sequence[tuple[str, list[Any], list[float], list[float]]]
    ) -> tuple[float, int]:
        return _run_harness_grpo_update(self, group_bundles)

    def close(self) -> None:
        server = self._guard_server
        if server is not None:
            self._guard_server = None
            try:
                server.stop()
            except Exception as exc:
                logger.debug("GuardProxyServer stop ignored error: %s", exc)
        if self._owns_vllm_server and self._coordinator is not None:
            try:
                self._coordinator.stop_server()
            except Exception as exc:
                logger.debug("Sleep-mode vLLM stop ignored error: %s", exc)
            self._owns_vllm_server = False
        elif self._coordinator is not None and hasattr(self._coordinator, "unload_all_loras"):
            try:
                self._coordinator.unload_all_loras()
            except Exception as exc:
                logger.debug("Sleep-mode vLLM LoRA unload ignored error: %s", exc)
        req_cancel = getattr(self.bridge, "request_cancel", None)
        if callable(req_cancel):
            try:
                req_cancel()
            except Exception as exc:
                logger.debug("Harbor bridge request_cancel ignored error: %s", exc)
        cleanup_active = getattr(self.bridge, "cleanup_active_batches", None)
        if callable(cleanup_active):
            try:
                cleanup_active()
            except Exception as exc:
                logger.debug("Harbor active batch cleanup ignored error: %s", exc)
            return
        run_id = getattr(self.bridge, "run_id", None)
        if run_id:
            try:
                from actuator.adapters.trl.harbor_openenv import cleanup_run_containers

                cleanup_run_containers(str(run_id))
            except Exception as exc:
                logger.debug("Harbor container cleanup ignored error: %s", exc)

    @staticmethod
    def _refuse_if_resume(resume_from_checkpoint: str | bool | Path | None) -> None:
        if resume_from_checkpoint is True or (
            isinstance(resume_from_checkpoint, (str, Path)) and str(resume_from_checkpoint).strip()
        ):
            raise ActuatorRefusal(
                "SingleGpuHarnessGRPOTrainer does not support resume_from_checkpoint because "
                "sleep/wake harness checkpoints save weights only without optimizer, scheduler, or "
                "rollout state; pass init_adapter_path to warm-start from a saved adapter instead.",
                code="resume_unsupported",
                facts={"resume_from_checkpoint": str(resume_from_checkpoint)},
            )

    def train(
        self,
        resume_from_checkpoint: str | bool | None = None,
        trial: Any = None,
        ignore_keys_for_eval: list[str] | None = None,
        **kwargs: Any,
    ) -> TrainOutput:
        self._refuse_if_resume(
            resume_from_checkpoint
            if (resume_from_checkpoint is not None and resume_from_checkpoint is not False)
            else getattr(self.args, "resume_from_checkpoint", None)
        )
        return _run_harness_train_loop(self)
