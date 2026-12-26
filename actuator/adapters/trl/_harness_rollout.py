"""Harbor coding-agent harness rollout policy, health telemetry, and 1-GPU sleeping vLLM."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import multiprocessing
import os
import shutil
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from trl.trainer.async_grpo_trainer import Rollout, TurnRecord

from actuator.adapters.trl import _grpo_shared as _gs
from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge, RolloutsStopped
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessTarget,
    RolloutRequest,
    RolloutResult,
    harness_training_reasoning_effort,
)
from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard, has_guard_block_notice
from actuator.io.atomic import atomic_write_json
from actuator.probes.abstention import GracefulRewardWrapper
from actuator.recipes.schema import ApplianceRecipe, hub_source
from actuator.runtime._process import assert_loopback_url
from actuator.runtime.launch import managed_vllm_server
from actuator.runtime.vllm_server import VllmControl, round_vllm_lora_rank, vllm_health

logger = logging.getLogger(__name__)
RECENT = 32
HEALTH_FILE = ".harness-health.json"
ROWS_KEY = "rows_of_group"
HARNESS_ALERTS = {
    "truncation_rate": ("high_truncation", 0.20),
    "zero_spread_rate": ("high_zero_spread", 0.45),
    "compaction_rate": ("high_compaction", 0.15),
    "turn_mismatch_rate": ("turn_mismatch_spike", 0.05),
    "verifier_error_rate": ("verifier_errors", 0.05),
    "guard_block_rate": ("guard_blocks", 0.10),
}
_CAUSES = ("template_mismatch", "retoken_mismatch", "others_mismatch")
_GROUPS_PER_STEP = 4
_MOST_TOOL_CALLS = 30.0


@dataclasses.dataclass(frozen=True)
class HarnessPlan:
    """What the harness rollout process plays and how it scores it."""

    run_id: str
    lora_name: str
    model: str
    seed: int
    tasks: list[Path]
    targets: list[HarnessTarget]
    patch_dir: Path | None
    containers: int
    max_output_tokens: int
    guard_plugins: tuple[str, ...] | None
    token_weight_mode: str
    efficiency_weight: float
    graceful_abstention: bool
    by_step: bool

    def request(self, index: int, attempt: int, generations: int, **served: Any) -> RolloutRequest:
        task = self.tasks[index % len(self.tasks)]
        group = f"g{index}-{task.name}"
        drawn = hashlib.sha256(f"{self.seed}:{group}".encode()).digest()[:8]
        return RolloutRequest(
            task_id=task.name,
            task_dir=task,
            harness=self.targets[int.from_bytes(drawn, "big") % len(self.targets)],
            group_id=group,
            attempt_idx=attempt,
            harness_patch_dir=self.patch_dir,
            seed=self.seed + index * generations + attempt,
            **served,
        )


def resolve_harbor_task_dirs(recipe: ApplianceRecipe) -> list[Path]:
    from actuator.adapters.trl.environments import _split_tasks
    from actuator.data.rows import split_parts
    from actuator.harness.task_sets import task_folders

    asked = recipe.transform
    if "train" in (split_parts(asked.dataset or "") or {}):
        folders = [Path(row["task_dir"]) for row in _split_tasks(recipe, "train").rows]
    else:
        folders = task_folders(asked.environment or "")
    if asked.task_ids:
        folders = [folder for folder in folders if folder.name in asked.task_ids]
    if not folders:
        raise ActuatorRefusal(f"No Harbor tasks found for {asked.environment!r}.")
    return folders


def uses_harness_sleep_wake(recipe: ApplianceRecipe) -> bool:
    if recipe.transform.kind != "grpo" or not recipe.transform.harnesses:
        return False
    mode = recipe.transform.execution_mode
    if mode == "sleep_wake_1gpu" or os.environ.get("ACTUATOR_VLLM_SLEEP_MODE") == "1":
        return True
    server = recipe.trainer_args.get("vllm_server_base_url")
    if mode == "shared_vllm_async" or server or os.environ.get("ACTUATOR_VLLM_SERVER"):
        return False
    import torch

    return torch.cuda.device_count() <= 1


def harness_plan(recipe: ApplianceRecipe) -> HarnessPlan:
    asked = recipe.transform
    names = asked.harnesses
    dr_grpo = str(recipe.trainer_settings.loss_type or "").lower() == "dr_grpo"
    lora_name = asked.vllm_lora_name or f"actuator-{names[0] if names else 'harness'}"
    targets = [
        HarnessTarget(
            name=name,
            dataset=asked.environment or "",
            sandbox=asked.sandbox or "docker",
            model=recipe.model,
            reasoning_effort=harness_training_reasoning_effort(recipe),
            agent_timeout_sec=asked.agent_timeout_sec or 600.0,
            agent_step_limit=asked.agent_step_limit or 30,
            allow_task_env=asked.allow_task_env,
        )
        for name in names
    ]
    return HarnessPlan(
        run_id=_gs.slug_name(os.environ.get("ACTUATOR_RUN_ID") or recipe.run.id, 64, "run-harness"),
        lora_name=_gs.slug_name(lora_name, 64, "actuator-harness"),
        model=hub_source(recipe.model)[0],
        seed=int(recipe.run.seed or 0),
        tasks=resolve_harbor_task_dirs(recipe),
        targets=targets,
        patch_dir=Path(asked.harness_patch_dir) if asked.harness_patch_dir else None,
        containers=asked.max_concurrent_containers or 1,
        max_output_tokens=int(recipe.trainer_settings.max_length or 8192),
        guard_plugins=tuple(asked.guard_plugins) if asked.guard else None,
        token_weight_mode=asked.token_weight_mode or ("dr_grpo" if dr_grpo else "uniform"),
        efficiency_weight=asked.efficiency_weight or 0.0,
        graceful_abstention=asked.graceful_abstention,
        by_step=uses_harness_sleep_wake(recipe),
    )


def _mismatch_cause(told: Sequence[int], asked: int, now: Sequence[int], compacted: bool) -> str:
    pairs = enumerate(zip(told, now, strict=False))
    same = next((at for at, (a, b) in pairs if a != b), min(len(told), len(now)))
    if compacted or same == len(now):
        return "template_mismatch"
    if len(told) - same <= 4:
        return "retoken_mismatch"
    at = next((i for i in range(same, len(now) - 3) if now[i : i + 4] == told[-4:]), None)
    if at is None:
        belongs = len(now) < len(told) or same >= asked - 4
        return "template_mismatch" if belongs else "others_mismatch"
    old = told[same:]
    new = now[same : at + 4]
    rev = enumerate(zip(reversed(old), reversed(new), strict=False))
    kept = next((i for i, (a, b) in rev if a != b), min(len(old), len(new)))
    return (
        "retoken_mismatch"
        if kept < len(old) <= kept + 4 and kept < len(new) <= kept + 4
        else "template_mismatch"
    )


def _rates(seen: Counter[str]) -> dict[str, float]:
    over = {
        **dict.fromkeys(("zero_spread_rate", "all_pass_rate", "all_fail_rate"), seen["scored"]),
        "turn_mismatch_rate": max(seen["transitions"], seen["episodes"])
        if seen["turn_mismatch_rate"]
        else seen["transitions"],
    }
    return {
        name: seen[name] / max(1, over.get(name, seen["episodes"]))
        for name in dict.fromkeys((*HARNESS_ALERTS, *over))
    }


def _scored(result: RolloutResult) -> bool:
    return result.ok and result.infra_error is None and math.isfinite(result.correctness)


class HarnessHealth:
    """Rollout health tracker shared via disk between the rollout process and trainer."""

    def __init__(self, file: Path) -> None:
        self._file = file
        saved = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
        self._totals = Counter(saved.get("totals"))
        self._groups = deque(map(Counter, saved.get("groups", ())), maxlen=RECENT)
        self._guarded = saved.get("guard_proxy")
        self.guard: GuardProxyServer | None = None

    def _save(self) -> None:
        if self.guard is not None:
            self._guarded = self.guard.stats()
        atomic_write_json(
            self._file,
            {"totals": self._totals, "groups": list(self._groups), "guard_proxy": self._guarded},
        )

    def count_started(self) -> None:
        self._totals["started"] += 1
        self._save()

    def record_group(
        self,
        results: Sequence[RolloutResult],
        *,
        trained: bool,
        max_output_tokens: int,
        step_limit: int,
    ) -> None:
        seen = Counter(groups=1, groups_trained=trained, episodes=len(results))
        scores = []
        for result in results:
            turns = [turn for turn in result.turns if turn.prompt_ids]
            causes = Counter()
            for last, now in zip(turns, turns[1:], strict=False):
                told = last.prompt_ids + last.output_ids
                if now.prompt_ids[: len(told)] != told:
                    cause = _mismatch_cause(
                        told, len(last.prompt_ids), now.prompt_ids, now.compacted
                    )
                    causes[cause] += 1
            compacted = bool(result.compaction_count or any(t.compacted for t in result.turns))
            causes["template_mismatch" if compacted else "others_mismatch"] += max(
                0, result.turn_mismatch - causes.total()
            )
            if _scored(result):
                scores.append(result.correctness)
            seen["verifier_error_rate"] += not _scored(result)
            seen["truncation_rate"] += (
                result.timed_out == "agent"
                or any(len(turn.output_ids) >= max_output_tokens for turn in result.turns)
                or (not result.ok and len(result.turns) >= step_limit)
            )
            seen["compaction_rate"] += compacted
            seen["guard_block_rate"] += result.guard_blocks > 0
            seen["turn_mismatch_rate"] += causes.total()
            seen += causes
            seen["transitions"] += max(len(result.turns) - 1, result.turn_mismatch, 0)
        seen["scored"] = bool(scores)
        if scores and max(scores) - min(scores) <= 1e-8:
            seen["zero_spread_rate"] = 1
            seen["all_pass_rate"] = min(scores) >= 1.0
            seen["all_fail_rate"] = max(scores) <= 0.0
        self._groups.append(seen)
        self._totals += seen
        self._save()

    def summary(self, groups_per_step: Sequence[float]) -> dict[str, Any]:
        recent = sum(tuple(self._groups), Counter())
        rates = _rates(recent)
        alarming = rates | {
            "turn_mismatch_rate": recent["others_mismatch"]
            / max(1, recent["transitions"], recent["episodes"])
        }
        each = sum(groups_per_step) / len(groups_per_step) if groups_per_step else None
        critical = {
            "batch_starvation": each is not None and each < 2,
            "verifier_errors": rates["verifier_error_rate"] >= 0.25,
            "turn_mismatch_spike": True,
        }
        fired = [
            (code, name, alarming[name], most)
            for name, (code, most) in HARNESS_ALERTS.items()
            if alarming[name] > most
        ]
        if each is not None and each < _GROUPS_PER_STEP:
            fired.insert(0, ("batch_starvation", "groups_per_step", each, _GROUPS_PER_STEP))
        alerts = [
            {
                "code": c,
                "severity": "critical" if critical.get(c) else "warning",
                "metric": m,
                "value": v,
                "threshold": t,
            }
            for c, m, v, t in fired
        ]
        totals = self._totals
        return {
            "healthy": not alerts,
            "groups_per_step": each,
            **rates,
            "turn_mismatch_breakdown": {cause: recent[cause] for cause in _CAUSES},
            "alerts": alerts,
            "total_rollouts": totals["started"],
            "guard_proxy": self._guarded,
            "cumulative": {
                **{n: totals[n] for n in ("groups", "groups_trained", "episodes", *_CAUSES)},
                **_rates(totals),
            },
        }


def shape_rewards(results: Sequence[RolloutResult], plan: HarnessPlan) -> list[float]:
    right = [result.correctness if _scored(result) else math.nan for result in results]
    scores = [score for score in right if math.isfinite(score)]
    if not scores:
        return right
    bonus = [0.0] * len(results)
    if plan.efficiency_weight and max(scores) - min(scores) > 1e-8:
        for i, result in enumerate(results):
            if right[i] >= 1.0:
                bonus[i] = plan.efficiency_weight * max(
                    0.0, 1.0 - result.n_tool_calls / _MOST_TOOL_CALLS
                )
    if not plan.graceful_abstention:
        return [score + extra for score, extra in zip(right, bonus, strict=True)]
    kept = [i for i, score in enumerate(right) if math.isfinite(score)]
    judge = GracefulRewardWrapper(lambda _completions, **_: scores, group_size=len(kept))
    graceful = judge.score_group([results[i].final_text for i in kept], scores)
    rewards = [math.nan] * len(results)
    for i, reward in zip(kept, graceful, strict=True):
        rewards[i] = reward + (bonus[i] if right[i] > judge.correct_threshold else 0.0)
    return rewards


class SleepingVllm:
    """One-GPU harness vLLM server: awake during rollouts, asleep during training."""

    def __init__(self, model: str, url: str | None, *, level: int, **launch: Any) -> None:
        self.url = url and assert_loopback_url(url, label="Harness GRPO's vLLM server")
        self.model = model
        self.level = level
        self.launch = launch

    @contextlib.contextmanager
    def running(self, lora_rank: int, log: Path) -> Iterator[str]:
        with contextlib.ExitStack() as started:
            running = self.url is not None and vllm_health(self.url)
            if not running:
                self.url = started.enter_context(
                    managed_vllm_server(
                        self.model,
                        max_lora_rank=round_vllm_lora_rank(lora_rank, min_rank=8),
                        enable_sleep_mode=True,
                        port=urlsplit(self.url or "").port or 0,
                        log=log,
                        **self.launch,
                    )
                )
            self._control = VllmControl(self.url, timeout=120.0)
            if running:
                self._wake()
            yield self.url

    def _wake(self) -> None:
        if not self._control.wake(reload_weights=self.level >= 2):
            raise ActuatorRefusal(
                f"The vLLM server at {self.url} did not wake with its weights, so no attempts can "
                f"be played on it ({self._control.refused}); see its log."
            )

    @contextlib.contextmanager
    def awake(self, model: Any, folder: Path) -> Iterator[str]:
        self._wake()
        name = None
        try:
            _gs.save_active_adapter_only(model, folder)
            name = _gs.load_checked_lora_adapter(self._control.load_lora, folder.name, folder)
            yield name
        finally:
            if name is not None:
                self._control.unload_lora(name)
            shutil.rmtree(folder, ignore_errors=True)
            slept = self._control.sleep(self.level)
        if not slept:
            raise ActuatorRefusal(
                f"The vLLM server at {self.url} did not go to sleep, so the GPU has no room to "
                f"train ({self._control.refused}); see its log."
            )


class HarnessRolloutPolicy:
    """Pluggable rollout policy for Harbor coding-agent containers inside ActuatorRolloutLoop."""

    def __init__(
        self, loop: Any, plan: HarnessPlan, session: str, folder: Path, first: int
    ) -> None:
        self.loop = loop
        self.plan = plan
        self._session_name = session
        self._folder = folder
        self._first = first
        self._attempts: Counter[int] = Counter()
        self._begun = 0
        self._played: dict[str, tuple[RolloutResult, bool]] = {}
        self._installing = asyncio.Lock()

    async def setup(self) -> None:
        plan = self.plan
        self.loop._run_dir.mkdir(parents=True, exist_ok=True)
        self.health = HarnessHealth(self.loop._run_dir / HEALTH_FILE)
        self._bridge = HarborOpenEnvBridge(
            run_id=plan.run_id,
            trials_dir=self._folder,
            max_output_tokens=plan.max_output_tokens,
            max_concurrent_containers=plan.containers,
        )
        self._bridge.on_rollout_start = self.health.count_started
        self._guard_url = None
        with contextlib.ExitStack() as opened:
            if plan.guard_plugins is not None:
                proxy = GuardProxyServer(
                    self.loop.vllm_server_url, guard=ToolCallGuard(plugins=plan.guard_plugins)
                )
                proxy.start()
                opened.callback(proxy.stop)
                self._guard_url = proxy.url
                self.health.guard = proxy
            every_task = [self._request(index, 0) for index in range(len(plan.tasks))]
            self._session = opened.enter_context(
                self._bridge.session(every_task, self._session_name)
            )
            self._opened = opened.pop_all()
        self._watching = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        while not self.loop._stop_event.is_set():
            if not multiprocessing.parent_process().is_alive():
                self.loop._stop_event.set()
            await asyncio.sleep(0.2)
        self._bridge.request_cancel()

    async def close(self) -> None:
        self._watching.cancel()
        self._bridge.request_cancel()
        await self._session.settle()
        self._opened.close()

    def fits_token_allowance(self) -> bool:
        wanted = self._begun < self.loop._token_allowance.value
        self._begun += wanted
        return wanted

    def _request(self, index: int, attempt: int) -> RolloutRequest:
        loop = self.loop
        return self.plan.request(
            index,
            attempt,
            loop.config.num_generations,
            llm_url=loop.vllm_server_url,
            guard_url=self._guard_url,
            model_name=self.plan.model if loop.lora_name is None else loop._request_model,
        )

    async def generate_one(self, group_id: int) -> Rollout:
        request = self._request(self._first + group_id, self._attempts[group_id])
        self._attempts[group_id] += 1
        name = f"{request.group_id}-{request.attempt_idx}"
        try:
            async with self._installing:
                await asyncio.to_thread(self._bridge.harness_image, request)
            result = await self._session.play(request)
        except (asyncio.CancelledError, RolloutsStopped):
            if not self.loop._stop_event.is_set():
                raise
            return Rollout(
                [{"role": "assistant", "content": "", "name": name}], [], [], rollout_id=name
            )
        turns_checked = tuple(
            dataclasses.replace(t, guard_blocked=True)
            if has_guard_block_notice(t.assistant_text)
            else t
            for t in result.turns
        )
        blocks = max(result.guard_blocks, sum(t.guard_blocked for t in turns_checked))
        trained = [t for t in turns_checked if t.prompt_ids and t.output_ids]
        bad = sum(
            len(t.output_logprobs) != len(t.output_ids)
            or not all(map(math.isfinite, t.output_logprobs))
            for t in trained
        )
        updates: dict[str, Any] = {"turn_mismatch": result.turn_mismatch + bad}
        if blocks:
            updates.update(turns=turns_checked, guard_blocks=blocks, correctness=0.0, reward=0.0)
        result = dataclasses.replace(result, **updates)
        self._played[name] = (result, not bad)
        turns = [
            TurnRecord(list(t.prompt_ids), list(t.output_ids), list(t.output_logprobs))
            for t in (trained if not bad and _scored(result) else ())
        ]
        return Rollout(
            completion=[{"role": "assistant", "content": result.final_text, "name": name}],
            completion_ids=[token for turn in turns for token in turn.output_ids],
            turns=turns,
            tool_call_count=result.n_tool_calls,
            rollout_id=name,
        )

    async def score_group(self, group: Any, score_base: Any) -> list[Any]:
        plan = self.plan
        del self._attempts[group.group_id]
        played = [self._played.pop(said[0]["name"], None) for said in group.completions]
        if None in played:
            return []
        results = [result for result, _ in played]
        rewards = shape_rewards(results, plan)
        group.rollout_rewards = [value if math.isfinite(value) else None for value in rewards]
        able = [
            whole
            for result, whole in played
            if _scored(result) and any(t.prompt_ids and t.output_ids for t in result.turns)
        ]
        if able.count(False) > 0.5 * len(able):
            raise RuntimeError(
                f"Dropped {able.count(False)}/{len(able)} episodes in {results[0].group_id!r} due "
                "to missing logprobs."
            )
        for why in sorted({result.infra_error for result in results if result.infra_error}):
            logger.warning("Attempts at %s do not count: %s", results[0].group_id, why)
        url = self.loop.vllm_server_url
        if not any(map(_scored, results)) and not await asyncio.to_thread(vllm_health, url):
            raise ActuatorRefusal(f"The vLLM server at {url} stopped answering; see its log.")
        samples = await score_base(group)
        steps = max(target.agent_step_limit for target in plan.targets)
        self.health.record_group(
            results,
            trained=bool(samples),
            max_output_tokens=plan.max_output_tokens,
            step_limit=steps,
        )
        if plan.by_step:
            for sample in samples:
                sample.metrics[ROWS_KEY] = len(samples)
        return samples

    def adjust_advantages(self, group: Any, advantages: Any) -> Any:
        if self.plan.token_weight_mode != "episode_token_norm":
            return advantages
        sizes = np.array([len(ids) or np.nan for ids in group.completions_ids])
        return np.nan_to_num(advantages * np.nanmean(sizes) / sizes)
