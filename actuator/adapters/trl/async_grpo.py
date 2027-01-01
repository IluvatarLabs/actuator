"""Unified asynchronous GRPO trainer on TRL's ``AsyncGRPOTrainer`` (envs, agents, harnesses)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import json
import logging
import math
import os
import queue
import secrets
import shutil
import signal
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig
from trl.trainer.async_grpo_config import AsyncGRPOConfig
from trl.trainer.async_grpo_trainer import (
    AsyncGRPOTrainer,
    AsyncRolloutLoop,
    DataCollatorForRollout,
    Rollout,
    TreeRow,
    TurnRecord,
    unpad_tree,
)
from trl.trainer.utils import use_adapter

from actuator.adapters.trl import _grpo_shared as _gs
from actuator.adapters.trl._harbor_sandbox import cleanup_run_containers, stage_trials_dir
from actuator.adapters.trl._harness_rollout import (
    HARNESS_ALERTS,
    HEALTH_FILE,
    RECENT,
    ROWS_KEY,
    HarnessHealth,
    HarnessPlan,
    HarnessRolloutPolicy,
    SleepingVllm,
    harness_plan,
)
from actuator.adapters.trl._methods_rewards import none_scored
from actuator.adapters.trl.tito_proxy import AgentProxy
from actuator.cli.live import AGENT_ADDRESS_FILE
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.probes.envs.tool_call import parse_tool_calls
from actuator.probes.integrity import OnlineShortcutMonitor
from actuator.probes.reward import _run_file
from actuator.recipes.schema import ASYNC_DEFAULT_LOSS, ASYNC_IMPORTANCE_SAMPLING_MODE
from actuator.runtime.launch import TRAINING_LOG
from actuator.runtime.vllm_server import VllmControl

logger = logging.getLogger(__name__)
ROLLOUTS_FILE = "rollouts.jsonl"
SHORTCUTS_FILE = ".rollout-shortcuts.json"
_SAMPLE_FIELDS = (
    "input_ids",
    "completion_mask",
    "old_log_probs",
    "sampling_mask",
    "sampler_ids",
    "sampler_log_probs",
    "advantage",
    "group_id",
    "metrics",
)


@dataclasses.dataclass(frozen=True)
class RolloutSource:
    """How the rollout process builds the environment that plays and scores its episodes."""

    build: Callable[[], Any]
    disable_thinking: bool | None = None


@dataclasses.dataclass(frozen=True)
class AsyncOptions:
    """Options beyond TRL's own arguments for async GRPO and agent harnesses."""

    source: RolloutSource | None = None
    loss_type: str = "icepop"
    vllm_sync: str | None = None
    microbatch_tokens: int | None = None
    reward_uses_gpu: bool = False
    seq_veto_threshold: float = 1e-4
    more: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    plan: HarnessPlan | None = None
    server: SleepingVllm | None = None


def async_config(args: Any, options: AsyncOptions) -> AsyncGRPOConfig:
    """``GRPOConfig`` arguments as TRL's ``AsyncGRPOConfig``."""
    eval_strategy = str(getattr(args, "eval_strategy", "no")).strip().lower()
    if getattr(args, "load_best_model_at_end", False) or eval_strategy not in (
        "",
        "no",
        "intervalstrategy.no",
    ):
        raise ActuatorRefusal(
            "training.select_best is not supported with vllm_mode: async (TRL's AsyncGRPOTrainer "
            "does not run in-loop evaluation). Set training.select_best: false or use vllm_mode: "
            "colocate/server.",
            code="compat_conflict",
        )
    if not getattr(args, "vllm_importance_sampling_correction", True):
        raise ActuatorRefusal(
            "vllm_importance_sampling_correction: false cannot run with vllm_mode: async.",
            code="refused",
        )
    mode = getattr(args, "vllm_importance_sampling_mode", None) or "token_truncate"
    if mode != "token_truncate":
        raise ActuatorRefusal(
            f"vllm_importance_sampling_mode: {mode} requires token_truncate for async.",
            code="refused",
        )
    known = {field.name for field in dataclasses.fields(AsyncGRPOConfig)}
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(args) if f.name in known}
    for bound in ("vllm_importance_sampling_clip_min", "vllm_importance_sampling_clip_max"):
        if values.get(bound) is None:
            values.pop(bound, None)
    if not getattr(args, "vllm_server_base_url", None):
        host = getattr(args, "vllm_server_host", None) or "127.0.0.1"
        port = getattr(args, "vllm_server_port", 8000)
        values["vllm_server_base_url"] = f"http://{host}:{port}"
    load = dict(values.get("model_init_kwargs") or {})
    load.pop("attn_implementation", None)
    values.update(use_liger_kernel=False, score_centering=False, model_init_kwargs=load or None)
    if options.microbatch_tokens is not None:
        values["token_budget"] = options.microbatch_tokens
    return AsyncGRPOConfig(**{**values, **options.more})


class _Weighted:
    def __init__(self, func: Callable[..., Any], weight: float) -> None:
        self.func = func
        self.weight = weight
        self.__name__ = getattr(func, "__name__", type(func).__name__)

    def __call__(self, **kwargs: Any) -> list[float | None]:
        values = _gs.run_async(self.func(**kwargs))
        return [None if value is None else self.weight * value for value in values]


class _WithFiles:
    def __init__(self, loop: type[AsyncRolloutLoop], modules: Mapping[str, Any]) -> None:
        self.loop = loop
        self.files = [Path(module.__file__) for module in modules.values()]

    def __reduce__(self) -> Any:
        return _with_files, (self.loop, self.files)


def _with_files(loop: type[AsyncRolloutLoop], files: list[Path]) -> type[AsyncRolloutLoop]:
    for file in files:
        _run_file(file)
    return loop


class RolloutsEnded(Exception):
    """Why no step after this one can be trained, in words for the user."""


class _Rollouts:
    def __init__(self, stream: Any, trainer: Any) -> None:
        self.stream = stream
        self.trainer = trainer

    def __iter__(self) -> Iterator[Any]:
        try:
            yield from self.stream
        except RolloutsEnded as why:
            self.trainer.rollouts_ended = str(why)


class _OneEpoch(TrainerCallback):
    def on_epoch_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        control.should_training_stop = True


def _leave_to_the_trainer(*_: Any) -> None:
    """Ctrl-C reaches the trainer too, which stops this process cleanly."""


class ActuatorRolloutLoop(AsyncRolloutLoop):
    """Unified rollout loop for Actuator envs, external agents, and Harbor coding harnesses."""

    def __init__(
        self,
        *,
        source: RolloutSource | None = None,
        scale_rewards: str = "group",
        first_step: int = 0,
        run_dir: str | None = None,
        visible_gpus: str | None = None,
        plan: HarnessPlan | None = None,
        session: str | None = None,
        folder: Path | None = None,
        **kwargs: Any,
    ) -> None:
        if visible_gpus is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_gpus
        super().__init__(**kwargs)
        signal.signal(signal.SIGINT, _leave_to_the_trainer)
        self._source = source
        self._scale = scale_rewards
        self._first_step = first_step
        self._run_dir = Path(run_dir or self.config.output_dir)
        self._env: Any = None
        self._proxy: Any = None
        self._rows: dict[int, dict[str, Any]] = {}
        self._changed: dict[str, int] = {}
        self._harness: HarnessRolloutPolicy | None = (
            HarnessRolloutPolicy(
                self, plan, session or "", folder or self._run_dir, kwargs["dataset_start_index"]
            )
            if plan is not None
            else None
        )

    async def _run_loops(self, stop_event: asyncio.Event) -> None:
        try:
            await super()._run_loops(stop_event=stop_event)
        except ActuatorRefusal as why:
            left = asyncio.all_tasks() - {asyncio.current_task()}
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)
            self._exception_info_queue.put_nowait((ActuatorRefusal.__name__, str(why), ""))
            self._failed_event.set()

    async def setup(self) -> None:
        await super().setup()
        self._shortcuts = OnlineShortcutMonitor()
        self._unscored = 0
        self._any_scored = False
        if self._harness is not None:
            await self._harness.setup()
            return
        if self._source is None:
            return
        self._env = self._source.build()
        bind = getattr(self._env, "bind_runtime", None)
        if bind is not None and getattr(self._env, "tokenizer", None) is None:
            bind(tokenizer=self.tokenizer, disable_thinking=self._source.disable_thinking)
        if getattr(self._env, "runs_agent", False):
            self._start_agent_proxy()

    def _start_agent_proxy(self) -> None:
        config = self.config
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._proxy = AgentProxy(
            self.vllm_server_url,
            model=self._request_model,
            sampling={
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "min_p": config.min_p,
            },
            max_completion_tokens=config.max_completion_length,
            run_id=str(config.run_name or f"grpo-{uuid.uuid4().hex[:8]}"),
            policy_version=lambda: self.model_version,
            timeout=float(config.vllm_server_timeout),
        )
        self._proxy.start()
        (self._run_dir / AGENT_ADDRESS_FILE).write_text(f"{self._proxy.url}/v1\n", encoding="utf-8")

    async def close(self) -> None:
        if self._harness is not None:
            await self._harness.close()
        if self._proxy is not None:
            self._proxy.stop()
            (self._run_dir / AGENT_ADDRESS_FILE).unlink(missing_ok=True)
        close = getattr(self._env, "close", None)
        if close is not None:
            close()
        for unread in (self.rollout_buffer, self._metrics_queue):
            unread.cancel_join_thread()
        await super().close()

    def _fits_token_allowance(self) -> bool:
        if self._harness is not None and self._harness.plan.by_step:
            return self._harness.fits_token_allowance()
        return super()._fits_token_allowance()

    def _repeat_iterator(self) -> Any:
        for group_id, row_index, row in super()._repeat_iterator():
            if row is not None:
                self._rows[group_id] = row
            yield group_id, row_index, row

    async def generate_one(self, prompt: Any, tools: list[Any], group_id: int = 0) -> Rollout:
        if self._harness is not None:
            return await self._harness.generate_one(group_id)
        if self._env is None:
            return await super().generate_one(prompt, tools, group_id=group_id)
        row = self._rows.get(group_id, {"prompt": prompt})
        if self._proxy is not None:
            return await self._play_agent(row, group_id)
        state = await asyncio.to_thread(self._env.reset, row)
        try:
            return await self._play_turns(state, prompt, row)
        finally:
            await asyncio.to_thread(self._env.close_episode, state)

    async def _play_agent(self, row: Mapping[str, Any], group_id: int) -> Rollout:
        episode = f"g{group_id}-{uuid.uuid4().hex[:8]}"
        self._proxy.model = self._request_model
        key = self._proxy.open_session(episode)
        try:
            ended = await asyncio.to_thread(
                self._env.run_episode,
                row,
                episode_id=episode,
                base_url=f"{self._proxy.url}/v1",
                api_key=key,
                model=self._proxy.model,
            )
        finally:
            played = self._proxy.close_session(episode)
        if ended.unscored is not None:
            logger.warning("Episode %s has no reward: %s", episode, ended.unscored)
        self._changed[episode] = ended.changed_bytes
        reward = ended.reward if played.trained and math.isfinite(ended.reward) else None
        record = played.record(row.get("task_id"), reward)
        with (self._run_dir / ROLLOUTS_FILE).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        turns = [TurnRecord(t.prompt_ids, t.output_ids, t.logprobs) for t in played.trained]
        return Rollout(
            completion=[{"role": "assistant", "content": played.last_text}],
            completion_ids=[token for turn in turns for token in turn.output_ids],
            turns=turns,
            reward=reward,
            rollout_id=episode,
        )

    async def _play_turns(self, state: Any, prompt: Any, row: Mapping[str, Any]) -> Rollout:
        env = self._env
        messages = state.get("initial_messages") if isinstance(state, Mapping) else None
        messages = messages or prompt
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        messages = list(messages)
        multi_turn = getattr(env, "multi_turn", False)
        turns = []
        text = ""
        reward = None
        for _ in range(max(1, getattr(env, "max_turns", 6)) if multi_turn else 1):
            ids = self.tokenizer.apply_chat_template(
                messages,
                return_dict=False,
                add_generation_prompt=True,
                tools=getattr(env, "tools_schema", None) or None,
                chat_template=self.chat_template,
                **self.chat_template_kwargs,
            )
            turns.append(await self.generate_one_turn(ids))
            text = self.tokenizer.decode(turns[-1].output_ids, skip_special_tokens=True)
            if not multi_turn:
                break
            step = await asyncio.to_thread(env.step, state, text, parse_tool_calls(text) or None)
            if step.done:
                reward = float(step.reward)
                break
            info = step.info or {}
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {"role": info.get("observation_role") or "tool", "content": step.observation}
            )
            if info.get("context_reset"):
                messages = list(info["context_reset"])
        if reward is None:
            reward = float(await asyncio.to_thread(env.score, state, text, row))
        return Rollout(
            completion=[{"role": "assistant", "content": text}],
            completion_ids=[token for turn in turns for token in turn.output_ids],
            turns=turns,
            reward=reward if math.isfinite(reward) else None,
        )

    async def _calculate_rewards(self, group: Any) -> Any:
        rewards = await super()._calculate_rewards(group)
        if self._env is not None:
            rewards[:, np.array([reward is None for reward in group.rollout_rewards])] = np.nan
        return rewards

    def compute_advantages(self, group: Any) -> Any:
        advantages = np.asarray(_gs.group_advantages(group.rewards, scale=self._scale), dtype=float)
        if self._harness is not None:
            return self._harness.adjust_advantages(group, advantages)
        return advantages

    async def _score_group_base(self, group: Any) -> list[Any]:
        samples = await super()._score_group(group)
        scored = bool(np.isfinite(group.rewards).any())
        self._unscored = 0 if scored else self._unscored + 1
        self._any_scored = self._any_scored or scored
        causes = getattr(self._env, "causes", None)
        played = self._unscored * len(group.rewards)
        if causes and not self._any_scored and played >= self._first_step:
            raise none_scored(self._env.name, played, causes, self._env.advice)
        most = self._max_dropped_groups
        if self._unscored and self._unscored == most:
            raise ActuatorRefusal(
                f"In the last {most} groups no answer could be scored; the warnings above say why."
            )
        if not samples and self._dropped_in_a_row + 1 == most:
            raise ActuatorRefusal(
                f"In each of the last {most} groups all answers scored the same, so there is "
                "nothing left to learn from: the tasks are too easy or too hard for this model, "
                "or their score has too few steps."
            )
        self._rows.pop(group.group_id, None)
        changed = [
            self._changed.pop(rows[0].rollout_id, None) if rows else None
            for rows in group.completions_sequences
        ]
        for alert in self._shortcuts.observe(
            group.rewards.tolist(),
            step=self.model_version,
            completions=group.completions,
            diff_sizes=changed,
        ):
            print(alert.line(), flush=True)
        atomic_write_json(self._run_dir / SHORTCUTS_FILE, self._shortcuts.summary())
        return samples

    async def _score_group(self, group: Any) -> list[Any]:
        if self._harness is not None:
            return await self._harness.score_group(group, self._score_group_base)
        return await self._score_group_base(group)


class AsyncAgenticGRPOTrainer(AsyncGRPOTrainer):
    """Canonical async GRPO trainer: environments, external agents, and coding-agent harnesses."""

    loop_cls = ActuatorRolloutLoop
    actuator_vllm_mode = "async"
    run_dir: Path | None = None
    rollouts_ended: str | None = None

    def __init__(
        self,
        *,
        model: Any,
        args: Any,
        reward_funcs: Any = (),
        eval_dataset: Any = None,
        peft_config: Any = None,
        async_options: AsyncOptions = AsyncOptions(),
        **kwargs: Any,
    ) -> None:
        self.plan = async_options.plan
        self.server = async_options.server
        self._step_groups = args.per_device_train_batch_size * args.gradient_accumulation_steps
        if self.server is not None:
            args.gradient_accumulation_steps = 1
            self.actuator_vllm_mode = "server"
        self._loss_cfg = _gs.build_off_policy_loss_config(
            args,
            async_options.loss_type,
            seq_veto_threshold=async_options.seq_veto_threshold,
        )
        self.beta = self._loss_cfg.beta
        self._vllm_sync = async_options.vllm_sync
        self.eval_dataset = eval_dataset
        self.actuator_shortcuts = SimpleNamespace(summary=self._shortcuts_summary)
        weights = args.reward_weights or [1.0] * len(reward_funcs)
        self.dr_grpo = (
            self.plan.token_weight_mode == "dr_grpo"
            if self.plan is not None
            else async_options.loss_type == "dr_grpo"
        )
        plain = self.dr_grpo or args.scale_rewards in (False, "none")
        gpus = os.environ.get(
            "CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(torch.cuda.device_count()))
        )
        step = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
        self._rollout_loop_kwargs: dict[str, Any] = {
            "source": async_options.source,
            "scale_rewards": "none" if plain else "group",
            "first_step": step,
            "visible_gpus": gpus if async_options.reward_uses_gpu else None,
        }
        super().__init__(
            model=model,
            args=async_config(args, async_options),
            reward_funcs=[
                func if weight == 1.0 else _Weighted(func, float(weight))
                for func, weight in zip(reward_funcs, weights, strict=True)
            ],
            peft_config=None if hasattr(model, "peft_config") else peft_config,
            **kwargs,
        )
        self.add_callback(_OneEpoch())
        ran = [name for name in sys.modules if name.startswith("actuator_reward_")]
        self._user_modules = {name: sys.modules[name] for name in ran}
        if self.rollout_worker is not None and self._num_prompts:
            self.rollout_worker._loop_kwargs["max_dropped_groups"] = max(RECENT, self._num_prompts)
        if self.plan is not None:
            self._lora_name = self.plan.lora_name
            if self.accelerator.is_main_process:
                self.rollout_worker._loop_kwargs.update(
                    plan=self.plan,
                    lora_name=self.plan.lora_name if self._lora_sync else None,
                    **({"scale_rewards": "none"} if self.dr_grpo else {}),
                )
        elif self.rollout_worker is not None and self._lora_sync:
            self._lora_name += f"-{secrets.token_hex(4)}"
            self.rollout_worker._loop_kwargs["lora_name"] = self._lora_name
        if self.vllm_client is not None and self.server is None:
            loader = (
                VllmControl(self.args.vllm_server_base_url, timeout=120.0).load_lora
                if self.plan is not None and self.accelerator.is_main_process
                else self.vllm_client.load_lora_adapter
            )
            self.vllm_client.load_lora_adapter = functools.partial(
                _gs.load_checked_lora_adapter, loader
            )

    @property
    def shown_in(self) -> Path:
        return Path(self.run_dir or self.args.output_dir)

    def _shortcuts_summary(self) -> dict[str, Any]:
        path = self.shown_in / SHORTCUTS_FILE
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def _init_lora_sync(self, model: Any) -> bool:
        if self.server is not None:
            return True
        if self._vllm_sync == "merged":
            if self.vllm_client is not None:
                try:
                    self.vllm_client.get_world_size()
                except Exception as exc:
                    raise ActuatorRefusal(
                        "training.vllm_sync: merged requires a TRL vLLM server with weight-sync "
                        f"endpoints (`trl vllm-serve`); this server rejected weight sync ({exc}). "
                        "Use vllm_sync: adapter with --enable-lora or start `trl vllm-serve`.",
                        code="refused",
                    ) from exc
            return False
        try:
            adapter = super()._init_lora_sync(model)
        except Exception as exc:
            self.vllm_client.wait_for_server_ready()
            logger.warning("vLLM /server_info failed (%s); syncing the LoRA adapter.", exc)
            return True
        if self._vllm_sync in ("adapter", "lora") and not adapter:
            raise ActuatorRefusal(
                "training.vllm_sync: adapter needs vLLM --enable-lora.", code="refused"
            )
        return adapter

    def _sync_weight(self) -> None:
        if self.server is None:
            super()._sync_weight()
        else:
            self.model_version += 1
            self.rollout_worker.update_model_version(self.model_version)

    def harness_health(self) -> dict[str, Any]:
        logged = (row.get("batch/groups_per_step") for row in self.state.log_history)
        steps = [groups for groups in logged if groups is not None]
        return HarnessHealth(self.shown_in / HEALTH_FILE).summary(steps[-RECENT:])

    def train(self, *args: Any, **kwargs: Any) -> Any:
        if self.rollout_worker is not None:
            self.rollout_worker._loop_kwargs["run_dir"] = str(self.shown_in)
            self.rollout_worker._loop_cls = _WithFiles(self.loop_cls, self._user_modules)
            sys.modules.update(self._user_modules)
        if self.server is None:
            return super().train(*args, **kwargs)
        rank = _gs.validate_lora_for_vllm(self.accelerator.unwrap_model(self.model))
        with self.server.running(rank, self.shown_in / TRAINING_LOG) as url:
            self.args.vllm_server_base_url = url
            return super().train(*args, **kwargs)

    def get_train_dataloader(self) -> Any:
        if self.server is not None:
            self._rollout_dataset = SimpleNamespace(wait_s=0.0, step_tokens=0)
            self.rollout_worker.token_allowance.value = 0
            return _Rollouts(iter(self._play_round, None), self)
        loader = super().get_train_dataloader()
        if self.accelerator.is_main_process:
            self._rollout_dataset.check_health_fn = self._still_coming
            batches = loader.dataset
            batches.dataset = _Rollouts(self._rollout_dataset, self)
            place = batches._place
            most = self.args.per_device_train_batch_size

            def within_batch(rows: list[Any], sample: Any) -> Any:
                free = [row for row in rows if len(row.samples) < most]
                return place(free, sample) if free else None

            batches._place = within_batch
        return loader

    def _next_groups(self, count: int) -> list[Any]:
        self.rollout_worker.token_allowance.value += count
        rows: list[Any] = []
        while count:
            try:
                row = self.rollout_queue.get(timeout=5.0)
            except queue.Empty:
                self._still_coming(self.args.rollout_worker_timeout)
                continue
            if isinstance(row, int):
                self._dropped_groups.add(row)
                count -= 1
                continue
            size = row.metrics.pop(ROWS_KEY)
            rows.append(row)
            count -= size == sum(other.group_id == row.group_id for other in rows)
        return rows

    def _play_round(self) -> list[dict[str, Any]]:
        started = time.perf_counter()
        folder = Path(self._lora_dir, f"{self._lora_name}-v{self.model_version}")
        rows: list[Any] = []
        with self.server.awake(self.accelerator.unwrap_model(self.model), folder):
            while not rows:
                rows = self._next_groups(self._step_groups)
        self._rollout_dataset.wait_s += time.perf_counter() - started
        packed = [TreeRow()]
        for row in rows:
            sample = {name: getattr(row, name) for name in _SAMPLE_FIELDS}
            if not packed[-1].fits(sample, self.args.token_budget):
                packed.append(TreeRow())
            packed[-1].add(sample)
        collate = DataCollatorForRollout(
            self.processing_class.pad_token_id,
            groups_trained=self._trained_groups,
            metrics=self._metrics["train"],
        )
        batches = [collate([[row]]) for row in packed]
        if self.dr_grpo:
            normalizer = float(
                sum(np.sum(np.diff(r.completion_mask, prepend=0) == 1) for r in rows)
                * self.args.max_completion_length
            )
        else:
            normalizer = float(sum(batch["global_n_tokens"][0] for batch in batches))
        return [{**batch, "normalizer": normalizer} for batch in batches]

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        step = super().training_step
        if self.server is None:
            return step(model, inputs, num_items_in_batch)
        return sum(step(model, batch, num_items_in_batch) for batch in inputs)

    def _still_coming(self, stale_after_s: float) -> None:
        for callback in self.callback_handler.callbacks:
            if hasattr(callback, "ends_now"):
                why = callback.ends_now(self.state.global_step)
                if why:
                    raise RolloutsEnded(why)
        try:
            self.rollout_worker.check_health(stale_after_s)
        except RuntimeError as exc:
            kind, _, told = str(exc.__cause__).partition(": ")
            if kind != ActuatorRefusal.__name__:
                raise
            why = told.strip()
            logger.warning("Training stops here. %s", why)
            raise RolloutsEnded(why) from exc

    def _save_checkpoint(self, model: Any, trial: Any) -> None:
        if self.plan is not None and self.accelerator.is_main_process:
            if self.control.should_training_stop:
                self.rollout_worker.stop()
            folder = Path(self._get_output_dir(trial=trial), f"checkpoint-{self.state.global_step}")
            folder.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(FileNotFoundError):
                shutil.copy(self.shown_in / HEALTH_FILE, folder)
        super()._save_checkpoint(model, trial)

    def _inner_training_loop(self, *args: Any, **kwargs: Any) -> Any:
        self.rollouts_ended = None
        session = folder = None
        if self.plan is not None and self.accelerator.is_main_process:
            counted = self.shown_in / HEALTH_FILE
            counted.unlink(missing_ok=True)
            resumed = kwargs.get("resume_from_checkpoint")
            if resumed:
                with contextlib.suppress(FileNotFoundError):
                    shutil.copy(Path(resumed, HEALTH_FILE), counted)
            session = f"{self.plan.run_id[:48]}-{secrets.token_hex(4)}"
            folder = stage_trials_dir(session)
            self.rollout_worker._loop_kwargs.update(session=session, folder=folder)
        try:
            done = super()._inner_training_loop(*args, **kwargs)
        except ValueError:
            if self.rollouts_ended is None or self._trained_groups:
                raise
            done = self._finalize_training(kwargs.get("trial"), 0, time.time())
        finally:
            if self.rollout_worker is not None and self._lora_sync and self.server is None:
                oldest = max(1, self.model_version - self.args.max_staleness)
                for version in range(oldest, self.model_version + 1):
                    try:
                        self.vllm_client.unload_lora_adapter(f"{self._lora_name}-v{version}")
                    except Exception as exc:
                        logger.debug("%s-v%d not unloaded: %s", self._lora_name, version, exc)
            if session is not None and folder is not None:
                cleanup_run_containers(session, folder)
                shutil.rmtree(folder, ignore_errors=True)
        if self.rollouts_ended is not None and not self.state.global_step:
            raise ActuatorRefusal(f"{self.rollouts_ended} No step was trained.", code="refused")
        return done

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        if self.accelerator.is_main_process:
            if self.plan is not None:
                told = self.harness_health()
                logs.update(
                    {f"harness/{name}": float(told[name]) for name in ("healthy", *HARNESS_ALERTS)}
                )
            trained = len(self._trained_groups)
            logs["groups/played"] = float(trained + len(self._dropped_groups))
            logs["groups/trained"] = float(trained)
        super().log(logs, *args, **kwargs)

    def compute_loss(
        self, model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        present = inputs["attention_mask"].bool()
        trained = inputs["token_index"] >= 0
        index = inputs["token_index"][trained]
        rows = {
            name: inputs[name][present].unsqueeze(0)
            for name in ("input_ids", "position_ids", "shift_labels")
        }
        rows.update(fused_lm_head=True, **unpad_tree(inputs))
        started = time.time()
        out = model(**rows, **({"output_router_logits": True} if self.aux_loss_enabled else {}))
        self._last_forward_time_s = time.time() - started
        seg = inputs["segment_id"][trained]
        sizes = torch.bincount(seg)
        order = torch.argsort(seg, stable=True)
        s_rows = seg[order]
        cols = torch.arange(len(order), device=order.device) - (sizes.cumsum(0) - sizes)[s_rows]
        shape = (len(sizes), int(sizes.max()))

        def lay(flat: Any) -> Any:
            return flat.new_zeros(shape).index_put((s_rows, cols), flat[order])

        mask = lay(torch.ones_like(seg)).bool()
        reference = None
        if self.beta > 0.0:
            unwrapped = self.accelerator.unwrap_model(model)
            name = "reference" if "reference" in unwrapped.peft_config else None
            with torch.no_grad(), use_adapter(unwrapped, name):
                reference = lay(model(**rows).log_probs.flatten()[index])
        tokens = inputs["global_n_tokens"][0]
        normalizer = inputs.get("normalizer")
        if normalizer is None:
            normalizer = (
                float(len(mask) * self.args.max_completion_length)
                if self.dr_grpo
                else (tokens / self.accelerator.num_processes).clamp(min=1.0).float()
            )
        loss, metrics = _gs.compute_off_policy_loss(
            lay(out.log_probs.flatten()[index]),
            lay(inputs["old_log_probs"][trained]),
            lay(inputs["advantages"][trained])[:, 0],
            mask,
            dataclasses.replace(self._loss_cfg, beta=self.beta),
            normalizer=normalizer,
            ref_logps=reference,
        )
        if self.aux_loss_enabled:
            loss = loss + self.router_aux_loss_coef * out.aux_loss
        logged = self._metrics["train"]
        logged["entropy"].append(out.entropy.detach().flatten()[index].mean().item())
        _gs.record_off_policy_metrics(logged, metrics)
        forward_tokens = float(inputs["global_n_forward_tokens"][0])
        mean_length = float(inputs["mean_seq_len"][0])
        self._step_forward_tokens += forward_tokens
        self._step_trained_tokens += float(tokens)
        self._step_seq_len_weighted += mean_length * forward_tokens
        self._step_samples += forward_tokens / mean_length
        self._step_forward_s += self._last_forward_time_s
        loss = loss / self.current_gradient_accumulation_steps
        return (loss, out) if return_outputs else loss


def harness_grpo(job: Any) -> type[AsyncAgenticGRPOTrainer]:
    """Fill ``job`` for a policy played by a coding-agent harness on ``AsyncAgenticGRPOTrainer``."""
    recipe = job.recipe
    args = job.args
    told = recipe.trainer_args
    settings = recipe.trainer_settings
    url = told.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER")
    url = str(url).rstrip("/") if url else None
    generations = max(2, int(told.get("num_generations") or 4))
    plan = harness_plan(recipe)
    known = {field.name for field in dataclasses.fields(GRPOConfig)}
    more = {name: args.pop(name) for name in set(args) - known}
    asked = _gs.resolve_off_policy_loss_type(args, "ppo" if plan.by_step else ASYNC_DEFAULT_LOSS)
    step = int(args.get("per_device_train_batch_size") or 1) * int(
        args.get("gradient_accumulation_steps") or 1
    )
    if not {"generation_batch_size", "steps_per_generation"} & set(args) and step % generations:
        args["generation_batch_size"] = math.lcm(step, generations)
    args.update(
        num_generations=generations,
        max_completion_length=plan.max_output_tokens,
        vllm_importance_sampling_mode=ASYNC_IMPORTANCE_SAMPLING_MODE,
    )
    longest = int(told.get("vllm_max_model_length") or settings.max_length or 16384)
    server = None
    if plan.by_step:
        server = SleepingVllm(
            recipe.model,
            url,
            level=recipe.transform.vllm_sleep_level or 1,
            gpu_memory_utilization=float(told.get("vllm_gpu_memory_utilization") or 0.85),
            max_model_len=longest,
            tool_call_parser=told.get("vllm_tool_call_parser"),
        )
    elif url:
        args["vllm_server_base_url"] = url
    else:
        raise ActuatorRefusal(
            "Harness GRPO needs vLLM server (vllm_server_base_url or ACTUATOR_VLLM_SERVER).",
            code="refused",
        )
    job.rows = Dataset.from_list(
        [{"prompt": [{"role": "user", "content": task.name}]} for task in plan.tasks]
    )
    job.given["async_options"] = AsyncOptions(
        loss_type=asked,
        vllm_sync=settings.vllm_sync,
        microbatch_tokens=settings.microbatch_tokens or (longest if server else None),
        seq_veto_threshold=1e-4 if server is None else 0.0,
        more={"rollout_worker_timeout": 600.0, **more, "max_concurrent_rollouts": plan.containers},
        plan=plan,
        server=server,
    )
    return AsyncAgenticGRPOTrainer
