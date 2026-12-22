"""AsyncAgenticGRPOTrainer and decoupled async weight-sync helpers."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from accelerate.utils import broadcast_object_list
from trl import GRPOTrainer

from actuator.adapters.trl._async_grpo_loss import (
    _collate_trajectories,
    _reference_adapter_context,
    _trim_pad_columns,
    compute_off_policy_loss,
)
from actuator.adapters.trl._async_grpo_orchestrator import (
    AsyncOrchestratorConfig,
    PolicyVersionTracker,
)
from actuator.adapters.trl._async_grpo_train_sync import (
    _ASYNC_LOSS_MAP as _ASYNC_LOSS_MAP,
    _LOOPBACK_OPENER as _LOOPBACK_OPENER,
    _WeightSyncJoinCallback,
    _adapter_sync_problem_impl,
    _build_default_async_config,
    _compute_async_subbatches,
    _files_sha256,
    _maybe_sync_weights_to_vllm_impl,
    _post_vllm_impl,
    _sync_adapter_impl,
)
from actuator.adapters.trl._grpo_shared import (
    Trajectory,
    _episode_buckets,
    vllm_api_base,
)
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.probes.envs.base import RolloutEnvironment
from actuator.probes.integrity import OnlineShortcutMonitor

if TYPE_CHECKING:
    from actuator.adapters.trl.tito_proxy import ExternalAgentTitoProxy

logger = logging.getLogger(__name__)
ROLLOUTS_FILE = "rollouts.jsonl"

__all__ = [
    "AsyncAgenticGRPOTrainer",
    "ROLLOUTS_FILE",
    "_WeightSyncJoinCallback",
    "_files_sha256",
]


class AsyncAgenticGRPOTrainer(GRPOTrainer):
    """Decoupled async agentic GRPO trainer supporting 1..M DDP/FSDP2 GPUs & multi-turn envs."""

    run_dir: Path | None = None

    def __init__(
        self,
        *args: Any,
        async_config: AsyncOrchestratorConfig | None = None,
        rollout_environment: RolloutEnvironment | None = None,
        inference_client: Any = None,
        on_weight_sync: Callable[[int], None] | None = None,
        async_loss_type: str | None = None,
        microbatch_tokens: int | None = None,
        vllm_sync: Literal["merged", "adapter"] | None = None,
        **kwargs: Any,
    ) -> None:
        self._async_loss_type = async_loss_type
        self._microbatch_tokens = microbatch_tokens
        self._vllm_sync = vllm_sync or "merged"
        self._rollout_environment = rollout_environment
        self._injected_client = inference_client
        self._on_weight_sync = on_weight_sync
        self._custom_rollout_func = kwargs.pop("rollout_func", None)
        self._custom_tools = kwargs.get("tools")
        self._custom_env_factory = kwargs.get("environment_factory")

        super().__init__(*args, **kwargs)
        self.async_config = async_config or _build_default_async_config(self)
        from actuator.recipes.schema import _TRL_GRPO_LOSSES

        trl_loss = str(getattr(self, "loss_type", "dapo")).strip().lower()
        if trl_loss in _TRL_GRPO_LOSSES:
            self.loss_type = trl_loss
        elif self.async_config.off_policy_loss.loss_type != "trl":
            self.loss_type = "dapo"
        self._version_tracker = PolicyVersionTracker(0)
        self._orchestrator: Any = None
        self._external_agent_proxy: ExternalAgentTitoProxy | None = None
        self.actuator_shortcuts = OnlineShortcutMonitor()
        self._last_synced_step = -1
        self._sync_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._pending_sync_future: concurrent.futures.Future[Any] | None = None
        self._adapter_dir: Path | None = None
        self._adapter_name = "default"
        self._published_adapters: list[str] = []
        self._unloaded_adapters: list[str] = []
        if self._vllm_sync == "adapter":
            self._init_adapter_sync()
        if self.accelerator.is_main_process:
            self._orchestrator = self._build_orchestrator()
        if hasattr(self, "add_callback"):
            self.add_callback(_WeightSyncJoinCallback(self))

    def _init_adapter_sync(self) -> None:
        problem: str | None = None
        if self.accelerator.is_main_process:
            try:
                problem = self._adapter_sync_problem()
            except Exception as exc:
                problem = f"The vLLM server could not be asked how it was started ({exc})."
        if self.accelerator.num_processes > 1:
            box = [problem]
            broadcast_object_list(box, from_process=0)
            problem = box[0]
        if problem is not None:
            raise ActuatorRefusal(
                (
                    f"{problem} Or remove training.vllm_sync: adapter, and the merged weights "
                    "are sent instead. Nothing was trained."
                ),
                code="refused",
            )
        model = self.accelerator.unwrap_model(self.model)
        self._adapter_name = str(model.active_adapters[0])
        self._adapter_dir = (
            Path(str(getattr(self.args, "output_dir", None) or ".")).resolve() / ".vllm_lora"
        )

    def _adapter_sync_problem(self) -> str | None:
        return _adapter_sync_problem_impl(self)

    def _vllm_base_url(self) -> str:
        return vllm_api_base(self.async_config.vllm_base_url)

    def _post_vllm(self, route: str, payload: Mapping[str, Any], *, timeout: float = 120.0) -> None:
        _post_vllm_impl(self, route, payload, timeout=timeout)

    def _sync_adapter(self, version: int) -> None:
        _sync_adapter_impl(self, version)

    def _default_async_config(self) -> AsyncOrchestratorConfig:
        return _build_default_async_config(self)

    def _build_orchestrator(self) -> Any:
        from actuator.adapters.trl.async_grpo import AsyncRolloutOrchestrator

        env = getattr(self, "_rollout_environment", None)
        if env is None and self._custom_env_factory is not None:
            from actuator.adapters.trl.environments import CallableEnvironmentAdapter

            env = CallableEnvironmentAdapter(self._custom_env_factory, name="environment_factory")
        if (
            env is not None
            and getattr(env, "tokenizer", None) is None
            and callable(getattr(env, "bind_runtime", None))
        ):
            eth = self.async_config.enable_thinking
            env.bind_runtime(
                tokenizer=self.processing_class,
                disable_thinking=(eth is False) if eth is not None else None,
            )
        rows = (
            [dict(item) for item in self.train_dataset]
            if self.train_dataset is not None
            else (env.dataset_rows() if env is not None else [])
        )
        reward_funcs: list[Any] = []
        reward_weights: list[float] | None = None
        env_transform: Any | None = None
        if env is None:
            reward_funcs = list(self.reward_funcs)
            if self.reward_weights is not None:
                reward_weights = [float(w) for w in self.reward_weights.tolist()]
        elif self.reward_funcs:
            env_rname = getattr(env.reward_func(), "__name__", "")

            def _matches_env_reward(fn_obj: Any) -> bool:
                if not env_rname:
                    return False
                seen: set[int] = set()
                cur: Any = fn_obj
                while cur is not None and id(cur) not in seen:
                    seen.add(id(cur))
                    if (
                        getattr(cur, "__name__", "") == env_rname
                        or getattr(cur, "_base_name", "") == env_rname
                    ):
                        return True
                    cur = getattr(cur, "__wrapped__", None)
                return False

            non_dup: list[tuple[Any, float]] = []
            for i, fn in enumerate(self.reward_funcs):
                w = float(self.reward_weights[i]) if self.reward_weights is not None else 1.0
                if _matches_env_reward(fn):
                    if hasattr(fn, "score_group") and env_transform is None:
                        env_transform = fn
                    continue
                non_dup.append((fn, w))
            if non_dup:
                reward_funcs = [p[0] for p in non_dup]
                reward_weights = [p[1] for p in non_dup]

        return AsyncRolloutOrchestrator(
            config=self.async_config,
            tokenizer=self.processing_class,
            prompt_rows=rows,
            inference_client=self._injected_client,
            reward_funcs=reward_funcs,
            reward_weights=reward_weights,
            environment=env,
            env_reward_transform=env_transform,
            tools=self._custom_tools,
            rollout_func=self._custom_rollout_func,
            version_tracker=self._version_tracker,
            run_id=getattr(self.args, "run_name", None) or None,
        )

    def start_external_agent_proxy(self) -> ExternalAgentTitoProxy:
        from actuator.adapters.trl.tito_proxy import ExternalAgentTitoProxy
        from actuator.cli.live import AGENT_ADDRESS_FILE

        if self._external_agent_proxy is not None:
            return self._external_agent_proxy
        orch = self._orchestrator
        if orch is None:
            raise ActuatorDefect("the agent proxy starts on the process that runs the episodes")
        cfg = self.async_config
        folder = self.run_dir or Path(str(getattr(self.args, "output_dir", None) or "."))
        stream_path = folder / ROLLOUTS_FILE
        stream_path.parent.mkdir(parents=True, exist_ok=True)
        stream_lock = threading.Lock()

        def _record(event: dict[str, Any]) -> None:
            if event.get("type") != "rollout.completed":
                return
            line = json.dumps(event["payload"]["record"], separators=(",", ":"))
            with stream_lock, stream_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

        proxy = ExternalAgentTitoProxy(
            cfg.vllm_base_url,
            model=orch.client._resolve_model_sync(),
            upstream_api_key=orch.client.api_key,
            sampling={
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "top_k": cfg.top_k,
                "min_p": cfg.min_p,
                "repetition_penalty": cfg.repetition_penalty,
            },
            max_completion_tokens=cfg.max_completion_length,
            max_sessions=max(1, cfg.max_concurrent_rollouts),
            run_id=orch.run_id,
            policy_version_fn=lambda: self._version_tracker.version,
            timeout=cfg.request_timeout,
            on_event=_record,
            before_forward=orch.wait_generate_slot,
            after_forward=orch._release_generate_slot_sync,
        ).start()
        orch.agent_proxy = proxy
        self._external_agent_proxy = proxy
        address = f"{proxy.base_url}/v1"
        self._agent_address_file = folder / AGENT_ADDRESS_FILE
        self._agent_address_file.write_text(address + "\n", encoding="utf-8")
        print(f"Agent address: {address}", flush=True)
        print(
            "  Each episode's agent gets its own address under it, /sessions/<episode>/v1, as "
            "OPENAI_BASE_URL with OPENAI_API_KEY; it answers on this computer only. Each finished "
            f"episode is written to {stream_path}.",
            flush=True,
        )
        return proxy

    def stop_external_agent_proxy(self) -> None:
        proxy = getattr(self, "_external_agent_proxy", None)
        if proxy is not None:
            self._external_agent_proxy = None
            proxy.stop()
        said = getattr(self, "_agent_address_file", None)
        if said is not None:
            said.unlink(missing_ok=True)
            self._agent_address_file = None

    def _flush_pending_weight_sync(self, *, timeout: float | None = None) -> None:
        fut = self._pending_sync_future
        if fut is not None:
            self._pending_sync_future = None
            fut.result(timeout=timeout)

    def _maybe_sync_weights_to_vllm(self) -> None:
        _maybe_sync_weights_to_vllm_impl(self)

    def _prepare_rank0_payload(self, world_size: int) -> Any:
        assert self._orchestrator is not None
        timeout = (
            self.async_config.batch_timeout
            if self.async_config.batch_timeout is not None
            else max(600.0, self.async_config.request_timeout * 4.0)
        )
        batch = self._orchestrator.take_batch(timeout=timeout)
        trajs = list(batch.trajectories)
        if not trajs:
            causes = dict(self._orchestrator.metrics.failure_causes)
            hint = f" Failure causes: {causes}." if causes else ""
            return (
                "__error__",
                f"Async rollout orchestrator produced 0 usable trajectories "
                f"(oversample_groups={batch.oversample_groups}, dropped_stale={batch.dropped_stale}).{hint} "
                "Verify the vLLM server is reachable and environment/reward scoring succeeds.",
            )
        steps_pg = max(1, int(getattr(self.args, "steps_per_generation", 1)))
        per_rank = max(steps_pg, math.ceil(len(trajs) / world_size))
        if per_rank % steps_pg:
            per_rank = ((per_rank // steps_pg) + 1) * steps_pg
        needed = per_rank * world_size
        has_cw = any(t.token_weights is not None for t in batch.trajectories)
        global_w = (
            sum(
                float(w)
                for t in batch.trajectories
                if t.token_weights is not None
                for w, m in zip(t.token_weights, t.loss_mask, strict=False)
                if m
            )
            if has_cw
            else 0.0
        )
        if len(trajs) < needed:
            ref = batch.trajectories[0]
            pad_p = ref.prompt_token_ids[:1] or [0]
            pad_c = ref.completion_token_ids[:1] or [0]
            while len(trajs) < needed:
                trajs.append(
                    Trajectory(
                        prompt_id=ref.prompt_id,
                        policy_version=ref.policy_version,
                        end_policy_version=ref.end_policy_version,
                        prompt_token_ids=list(pad_p),
                        completion_token_ids=list(pad_c),
                        completion_logprobs=[0.0] * len(pad_c),
                        loss_mask=[0] * len(pad_c),
                        completion_text="",
                        reward=math.nan,
                        advantage=0.0,
                        num_turns=0,
                        error="__pad__",
                        token_weights=[0.0] * len(pad_c) if has_cw else None,
                    )
                )
        shards = [trajs[r * per_rank : (r + 1) * per_rank] for r in range(world_size)]
        ep_buckets = _episode_buckets(batch.trajectories)
        ep_rewards = [
            batch.trajectories[i[0]].reward
            for _, i in ep_buckets
            if math.isfinite(batch.trajectories[i[0]].reward)
        ]
        stats = {
            "mean_staleness": batch.mean_staleness,
            "max_staleness": float(batch.max_staleness),
            "oversample_ratio": batch.oversample_groups
            / max(1, self.async_config.groups_per_batch),
            "adv_gate_acceptance": self._orchestrator.adv_gate.acceptance_rate,
            "dropped_stale": float(batch.dropped_stale),
            "mean_reward": sum(ep_rewards) / max(1, len(ep_rewards)),
            "mean_turns": sum(t.num_turns for t in batch.trajectories)
            / max(1, len(batch.trajectories)),
            "mean_segments": len(batch.trajectories) / max(1, len(ep_buckets)),
            "shortcut_alerts": float(self._watch_shortcuts(batch.trajectories)),
            "prefix_breaks": float(self._orchestrator.metrics.prefix_breaks),
        }
        return shards, stats, has_cw, global_w

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        self._maybe_sync_weights_to_vllm()
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        payload = (
            self._prepare_rank0_payload(world_size) if self.accelerator.is_main_process else None
        )
        if world_size > 1:
            box = [payload]
            broadcast_object_list(box, from_process=0)
            payload = box[0]
        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "__error__":
            raise ActuatorRefusal(str(payload[1]))
        shards, stats, has_cw, global_w = payload
        pad_id = (
            self.processing_class.pad_token_id
            if getattr(self.processing_class, "pad_token_id", None) is not None
            else (getattr(self.processing_class, "eos_token_id", None) or 0)
        )
        tensors = _collate_trajectories(
            shards[rank], pad_token_id=int(pad_id), device=self.accelerator.device
        )
        if has_cw and global_w > 0.0:
            tensors["batch_token_weight_sum"] = torch.tensor(
                global_w / max(1, world_size), dtype=torch.float32, device=self.accelerator.device
            )
        if self.beta != 0.0:
            tensors["ref_per_token_logps"] = self._compute_chunked_ref_logps(tensors)
        for key, value in stats.items():
            self._metrics["train"][f"async/{key}"].append(float(value))
        return tensors

    def _compute_chunked_ref_logps(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        ref_mb = max(1, int(self.args.per_device_train_batch_size))
        p_all = tensors["prompt_ids"]
        pm_all = tensors["prompt_mask"]
        c_all = tensors["completion_ids"]
        cm_all = tensors["completion_mask"]
        total_rows = p_all.size(0)
        max_comp = c_all.size(1)
        ref_full: torch.Tensor | None = None
        with torch.no_grad():
            ref_ctx = (
                nullcontext()
                if self.ref_model is not None
                else _reference_adapter_context(self.accelerator.unwrap_model(self.model))
            )
            target = self.ref_model if self.ref_model is not None else self.model
            with ref_ctx:
                for start in range(0, total_rows, ref_mb):
                    end = min(start + ref_mb, total_rows)
                    pc, pmc, cc, cmc, kept_c, _ = _trim_pad_columns(
                        p_all[start:end], pm_all[start:end], c_all[start:end], cm_all[start:end]
                    )
                    chunk_ref, _, _ = self._get_per_token_logps_and_entropies(
                        target, torch.cat([pc, cc], dim=1), torch.cat([pmc, cmc], dim=1), kept_c
                    )
                    if ref_full is None:
                        ref_full = torch.zeros(
                            (total_rows, max_comp), dtype=chunk_ref.dtype, device=chunk_ref.device
                        )
                    ref_full[start:end, :kept_c] = chunk_ref
        assert ref_full is not None
        return ref_full

    def _watch_shortcuts(self, trajectories: Sequence[Trajectory]) -> int:
        episodes = [
            max((trajectories[i] for i in idxs), key=lambda t: t.segment_index)
            for _, idxs in _episode_buckets(trajectories)
        ]
        episodes = [t for t in episodes if t.error is None]
        if not episodes:
            return 0
        diffs = [t.metadata.get("diff_bytes") for t in episodes]
        alerts = self.actuator_shortcuts.observe(
            [t.reward for t in episodes],
            step=int(self.state.global_step),
            completions=[t.completion_text for t in episodes],
            diff_sizes=diffs if any(d is not None for d in diffs) else None,
        )
        for alert in alerts:
            print(alert.line(), flush=True)
        return len(alerts)

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        loss_cfg = self.async_config.off_policy_loss
        if loss_cfg.loss_type == "trl":
            return super().training_step(model, inputs, num_items_in_batch)
        time_before = time.perf_counter()
        cp_ctx, inputs = (
            self._prepare_context_parallel_inputs(model, inputs)
            if hasattr(self, "_prepare_context_parallel_inputs")
            else (nullcontext, inputs)
        )
        with cp_ctx():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            prepared = self._prepare_inputs(inputs)
            sub_batches, n_chunks, local_real, mb_w_sum = _compute_async_subbatches(
                self, prepared, loss_cfg
            )
            del prepared

            kwargs: dict[str, Any] = {}
            if str(getattr(self.args, "optim", "") or "").lower() in (
                "lomo",
                "adalomo",
            ) and hasattr(self, "_get_learning_rate"):
                kwargs["learning_rate"] = self._get_learning_rate()
            is_ds = (
                "DEEPSPEED" in str(getattr(self.accelerator, "distributed_type", "") or "").upper()
            )
            if is_ds:
                kwargs["scale_wrt_gas"] = False

            total_loss: torch.Tensor | None = None
            eff_div = max(1, local_real)
            for chunk_idx, sub_in in enumerate(sub_batches):
                use_ns = (
                    n_chunks > 1
                    and chunk_idx < n_chunks - 1
                    and getattr(self.accelerator, "num_processes", 1) > 1
                    and not is_ds
                    and hasattr(self.accelerator, "no_sync")
                )
                with self.accelerator.no_sync(model) if use_ns else nullcontext():
                    with self.compute_loss_context_manager():
                        if getattr(self, "use_liger_kernel", False):
                            sub_in = {**sub_in, "_subbatch_divisor": eff_div}
                            if mb_w_sum is not None:
                                sub_in["_subbatch_weight_normalizer"] = mb_w_sum
                            sub_loss = self.compute_loss(
                                model, sub_in, num_items_in_batch=num_items_in_batch
                            )
                        else:
                            sub_loss = self._compute_loss(
                                model,
                                sub_in,
                                subbatch_divisor=eff_div,
                                subbatch_weight_normalizer=mb_w_sum,
                            )
                    if self.args.n_gpu > 1:
                        sub_loss = sub_loss.mean()
                    self.accelerator.backward(sub_loss, **kwargs)
                det = sub_loss.detach()
                total_loss = det if total_loss is None else (total_loss + det)

            if (
                self.args.torch_empty_cache_steps is not None
                and self.state.global_step % self.args.torch_empty_cache_steps == 0
                and torch.cuda.is_available()
            ):
                torch.cuda.empty_cache()

        self._step += 1
        self._current_train_step_time += time.perf_counter() - time_before
        if self._step % self.current_gradient_accumulation_steps == 0:
            self._metrics["train"]["step_time"].append(self._current_train_step_time)
            self._current_train_step_time = 0.0
        assert total_loss is not None
        return total_loss

    def _compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        *,
        subbatch_divisor: int = 1,
        subbatch_weight_normalizer: torch.Tensor | float | None = None,
    ) -> Any:
        loss_cfg = self.async_config.off_policy_loss
        if not self.model.training or loss_cfg.loss_type == "trl":
            return super()._compute_loss(model, inputs)
        live_beta = float(getattr(self, "beta", loss_cfg.beta))
        if live_beta != loss_cfg.beta:
            loss_cfg = dataclass_replace(loss_cfg, beta=live_beta)
        divisor = max(1, int(inputs.get("_subbatch_divisor", subbatch_divisor)))
        sb_norm = inputs.get("_subbatch_weight_normalizer", subbatch_weight_normalizer)

        p_ids, p_mask, c_ids, c_mask, logits_to_keep, (tool_m, samp_lp, tok_w, ref_lp) = (
            _trim_pad_columns(
                inputs["prompt_ids"],
                inputs["prompt_mask"],
                inputs["completion_ids"],
                inputs["completion_mask"],
                inputs.get("tool_mask"),
                inputs.get("sampling_per_token_logps"),
                inputs.get("token_weights"),
                inputs.get("ref_per_token_logps"),
            )
        )
        mask = c_mask if tool_m is None else (c_mask * tool_m)
        per_tok_lps, entropies, aux_loss = self._get_per_token_logps_and_entropies(
            model,
            torch.cat([p_ids, c_ids], dim=1),
            torch.cat([p_mask, c_mask], dim=1),
            logits_to_keep,
            compute_entropy=True,
            compute_aux_loss=self.aux_loss_enabled,
        )
        w_norm: torch.Tensor | float | None = None
        if inputs.get("batch_token_weight_sum") is not None:
            w_norm = inputs["batch_token_weight_sum"] / float(
                max(1, int(getattr(self.args, "steps_per_generation", 1)))
            )
        elif sb_norm is not None:
            w_norm = sb_norm

        loss, loss_metrics = compute_off_policy_loss(
            trainer_logprobs=per_tok_lps,
            inference_logprobs=samp_lp if samp_lp is not None else per_tok_lps.detach(),
            advantages=inputs["advantages"],
            loss_mask=mask,
            config=loss_cfg,
            ref_logprobs=ref_lp,
            token_weights=tok_w,
            weight_normalizer=w_norm,
        )
        if w_norm is None and divisor > 1:
            loss = loss / float(divisor)
        is_dummy = bool(inputs.get("_is_dummy_sync_chunk", False))
        if self.aux_loss_enabled and aux_loss is not None:
            if is_dummy:
                loss = loss + 0.0 * aux_loss
            else:
                coef = getattr(self, "router_aux_loss_coef", getattr(self, "aux_loss_coef", 0.0))
                loss = loss + (coef * aux_loss) / float(divisor)
        scaled = loss / (self.current_gradient_accumulation_steps if self.model.training else 1.0)
        has_active = bool(mask.bool().any()) and not is_dummy
        if has_active or (divisor == 1 and not is_dummy):
            for key, value in loss_metrics.items():
                self._metrics["train"][f"async/{key}"].append(float(value))
        if entropies is not None and has_active:
            self._metrics["train"]["entropy"].append(
                float(entropies[mask.bool()].detach().mean().item())
            )
        return scaled

    def train(self, *args: Any, **kwargs: Any) -> Any:
        try:
            if self.accelerator.is_main_process and getattr(
                self._orchestrator.environment if self._orchestrator else None, "runs_agent", False
            ):
                self.start_external_agent_proxy()
            if self._orchestrator is not None:
                self._orchestrator.start()
            return super().train(*args, **kwargs)
        finally:
            self.close_orchestrator()

    def close_orchestrator(self) -> None:
        self.stop_external_agent_proxy()
        if self._adapter_dir is not None and self.accelerator.is_main_process:
            shutil.rmtree(self._adapter_dir, ignore_errors=True)
        if self._pending_sync_future is not None:
            try:
                self._flush_pending_weight_sync(timeout=30.0)
            except Exception as exc:
                logger.debug("Ignoring pending weight sync error during close: %s", exc)
                self._pending_sync_future = None
        if self._sync_executor is not None:
            self._sync_executor.shutdown(wait=False)
            self._sync_executor = None
        if self._orchestrator is not None:
            self._orchestrator.stop()
