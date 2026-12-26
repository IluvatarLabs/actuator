"""Unified sync GRPO trainer: colocated/shared vLLM, compressed KV cache, and stop-and-swap."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import math
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from accelerate.utils import is_peft_model
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.generation.vllm_generation import VLLMGeneration
from trl.trainer.utils import nanmax, nanmin

from actuator.adapters.inference import kv_cache as _kv
from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode
from actuator.adapters.trl import _grpo_shared as _gs
from actuator.adapters.trl.fastpath.layer_stream import (
    is_layer_streamed,
    offload_resident_gpu_state,
    restore_resident_gpu_state,
)
from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot
from actuator.adapters.trl.rl_stability import is_moe_model
from actuator.compress.lora_gguf import export_peft_to_lora_gguf
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import full_judge_name, validate_judge_against_policy
from actuator.net.http import LoopbackHTTPClient
from actuator.probes.judge import JudgeConfig, LLMJudge
from actuator.recipes import memory
from actuator.recipes.compat import veto_requested
from actuator.recipes.hardware import vram_limit_gib
from actuator.recipes.schema import hub_source
from actuator.runtime import _process as _rp, llama_server as _ls, vllm_server as _vs

_ADAPTER = "default"
_FOLD_BYTES = 64 << 20
_ROW_LOSSES = ("grpo", "bnpo", "dr_grpo", "dapo")
_IMAGE_KEYS = ("pixel_values", "token_type_ids", "mm_token_type_ids", "num_images")
_GIB = 1024**3
_ANSWER_KEYS = ("answer", "solution", "ground_truth", "reference", "expected", "target")
_CONTEXT_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "seq_length",
    "max_seq_len",
    "model_max_length",
)
_POLICY = "actuator_seq_policy"
_JUDGE = "actuator_seq_judge"


def active_mask(batch: Mapping[str, Any]) -> Any:
    """The completion tokens a loss counts: tool output is context."""
    return batch["completion_mask"] * batch.get("tool_mask", 1)


def layer_stream_handle(model: Any) -> Any:
    """The handle of a model whose layers stream from memory, else ``None``."""
    return getattr(model, "_actuator_layer_stream_handle", None)


def _used_gib() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / _GIB


def _is_random(model: Any) -> bool:
    """Whether two forward passes of ``model`` in training mode can differ (dropout, jitter)."""

    def pos(v: Any) -> bool:
        if isinstance(v, dict):
            return any(map(pos, v.values()))
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0

    for m in model.modules():
        if (isinstance(m, torch.nn.Dropout) and pos(getattr(m, "p", 0))) or any(
            pos(getattr(m, n, 0)) for n in ("jitter_noise", "rank_dropout", "module_dropout")
        ):
            return True
    cfg = getattr(model, "config", None)
    return any(
        pos(v)
        for part in (cfg, getattr(cfg, "text_config", None))
        if part is not None
        for k, v in part.to_dict().items()
        if ("dropout" in k or k.endswith("pdrop") or "jitter" in k)
        and not k.startswith("classifier")
    )


class _FoldingGeneration(VLLMGeneration):
    """Colocated vLLM that, after its first full sync, receives only the weights a LoRA changes."""

    _layers: list[tuple[str, Any]] | None = None

    def _foldable(self) -> list[tuple[str, Any]]:
        model = self.model
        if list(model.peft_config) != [_ADAPTER] or getattr(
            model.config, "quantization_config", None
        ):
            return []
        if not all(
            ".lora_A." in n or ".lora_B." in n
            for n, p in model.named_parameters()
            if p.requires_grad
        ):
            return []
        layers = [(n, m) for n, m in model.named_modules() if getattr(m, "lora_A", None)]
        weights = {
            (m.base_layer.weight.untyped_storage().data_ptr(), m.base_layer.weight.storage_offset())
            for _, m in layers
            if hasattr(getattr(m, "base_layer", None), "weight")
        }
        if len(weights) != len(layers) or not all(
            isinstance(m.base_layer, torch.nn.Linear)
            and list(m.lora_A) == [_ADAPTER]
            and type(m.lora_A[_ADAPTER]) is type(m.lora_B[_ADAPTER]) is torch.nn.Linear
            and not (m.merged_adapters or m.disable_adapters or m.fan_in_fan_out)
            and not (m.use_dora.get(_ADAPTER) or m.lora_bias.get(_ADAPTER))
            and _ADAPTER not in getattr(m, "lora_variant", {})
            and m.base_layer.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not m.base_layer.weight.requires_grad
            for _, m in layers
        ):
            return []
        fix = self._fix_param_name_to_vllm
        extra = ["modules_to_save.default."]
        return [
            (fix(f"{n.removeprefix('base_model.model.')}.weight", extra_prefixes=extra), m)
            for n, m in layers
        ]

    def sync_weights(self) -> None:
        if not self._layers:
            super().sync_weights()
            if self._layers is None:
                self._layers = self._foldable()
            return

        def folded() -> Iterator[tuple[str, Any]]:
            for name, module in self._layers or ():
                weight = module.base_layer.weight
                down = module.lora_A[_ADAPTER].weight.to(weight.dtype).float()
                up = module.lora_B[_ADAPTER].weight.to(weight.dtype).float()
                out = torch.empty_like(weight)
                step = max(1, _FOLD_BYTES // (4 * weight.shape[1]))
                for start in range(0, len(out), step):
                    rows = slice(start, start + step)
                    torch.add(
                        weight[rows],
                        up[rows] @ down,
                        alpha=module.scaling[_ADAPTER],
                        out=out[rows],
                    )
                yield name, out

        with torch.no_grad():
            self.llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(
                folded()
            )
        self.llm.reset_prefix_cache()


# --- Stop-and-swap backends (vLLM & llama-server) and sequential judge ---


@contextlib.contextmanager
def trainer_paused(model: Any, optimizer: Any = None, ref_model: Any = None) -> Iterator[None]:
    """Move the model, its reference and the optimizer state off the GPU, and back afterwards."""
    with contextlib.ExitStack() as undo:
        undo.callback(torch.cuda.synchronize)
        stream = layer_stream_handle(model)
        streams = stream is not None and stream.pause().get("paused")
        if streams:
            undo.callback(stream.resume)
        for module in dict.fromkeys((model, ref_model)):
            if isinstance(module, torch.nn.Module) and not (streams and module is model):
                undo.callback(restore_resident_gpu_state, offload_resident_gpu_state(module))
        for slots in getattr(optimizer, "state", {}).values():
            for key in list(slots) if isinstance(slots, dict) else ():
                val = slots[key]
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    device = val.device
                    slots[key] = val.detach().to("cpu")
                    undo.callback(lambda s=slots, k=key, d=device: s.update({k: s[k].to(d)}))
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        yield


@contextlib.contextmanager
def _gpu_empty_afterwards() -> Iterator[None]:
    before = _used_gib()
    try:
        yield
    finally:
        deadline = time.monotonic() + 60.0
        while _used_gib() > before + 1.5 and time.monotonic() < deadline:
            time.sleep(0.5)


@dataclasses.dataclass(frozen=True)
class LentGpu:
    """The training GPU, and where the servers that borrow it write."""

    work_dir: Path
    card: str
    vram_limit_gb: float | None = None

    @contextlib.contextmanager
    def vllm(self, model: str, name: str, log: str, **settings: Any) -> Iterator[str]:
        settings["gpu_memory_utilization"] = _vs.clamp_vllm_gpu_utilization(
            settings["gpu_memory_utilization"], vram_limit_gb=self.vram_limit_gb, gpu_uuid=self.card
        )
        port = _rp.find_free_local_port()
        command, env, url = _vs.build_vllm_serve_cmd(
            model, port=port, served_model_name=name, **settings
        )
        with (
            _gpu_empty_afterwards(),
            _vs.start_vllm_server(
                command,
                port=port,
                env=env,
                cuda_visible_devices=self.card,
                log_path=self.work_dir / log,
            ) as server,
        ):
            _vs.wait_vllm_ready(server, timeout_s=600.0, poll_interval_s=1.5)
            yield url


@dataclasses.dataclass
class VllmPolicy:
    """Samples the policy with vLLM, serving the adapter of the round beside the base model."""

    gpu: LentGpu
    base_model: str
    revision: str | None
    tokenizer: Any
    settings: Mapping[str, Any]
    kind = "vllm"

    @contextlib.contextmanager
    def serving(self, policy: Path | None, lora_rank: int | None, number: int) -> Iterator[None]:
        self._served = _POLICY
        lora = None
        if lora_rank is not None:
            self._served = f"policy_r{number:04d}"
            lora = _vs.VllmLoraConfig(
                enable=True,
                max_lora_rank=_vs.round_vllm_lora_rank(lora_rank, min_rank=8),
                max_loras=2,
                lora_modules=(f"{self._served}={Path(policy).resolve()}",),
            )
        whole = policy is not None and lora is None
        with self.gpu.vllm(
            str(policy) if whole else self.base_model,
            _POLICY,
            f"round_{number:04d}_policy_vllm.log",
            **self.settings,
            revision=None if whole else self.revision,
            logprobs_mode="processed_logprobs",
            lora=lora,
        ) as url:
            self._client = LoopbackHTTPClient(url, timeout=180.0, max_retries=0)
            yield

    def _sample(self, prompt_ids: list[int], sampling: Mapping[str, Any]) -> list[tuple[Any, ...]]:
        body = {
            **sampling,
            "model": self._served,
            "prompt": prompt_ids,
            "logprobs": 0,
            "return_token_ids": True,
        }
        choices = self._client.post("/v1/completions", json_body=body).json().get("choices") or []
        if len(choices) != sampling["n"]:
            raise RuntimeError(f"vLLM returned {len(choices)} choices, expected {sampling['n']}.")
        out = []
        for choice in choices:
            ids = choice["token_ids"]
            logprobs = choice["logprobs"]["token_logprobs"]
            if len(ids) != len(logprobs) or not all(map(math.isfinite, logprobs)):
                raise RuntimeError("vLLM did not return finite log-probabilities for every token.")
            text = choice["text"] or self.tokenizer.decode(ids, skip_special_tokens=True)
            out.append((ids, logprobs, text, str(choice["finish_reason"] or "")))
        return out

    def generate(
        self, prompts: Sequence[list[int]], sampling: Mapping[str, Any]
    ) -> list[list[tuple[Any, ...]]]:
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda ids: self._sample(ids, sampling), prompts))


@dataclasses.dataclass
class LlamaServerPolicy:
    """Samples a packed-GGUF policy with llama.cpp's llama-server and the round's LoRA."""

    gpu: LentGpu
    base_gguf: Path
    manifest: Any
    tokenizer: Any
    max_model_len: int
    seed: int
    kind = "llama_server"

    @contextlib.contextmanager
    def serving(self, policy: Path | None, lora_rank: int | None, number: int) -> Iterator[None]:
        self._round = number
        context = max(512, self.max_model_len)
        shards = self.manifest.base_gguf_paths if self.manifest is not None else ()
        base = _ls.resolve_complete_gguf_shards(self.base_gguf, manifest_paths=shards)[0]
        program = _ls.resolve_llama_server_bin()
        lora = None
        if lora_rank is not None:
            lora = Path(policy) / "rollout_adapter.gguf"
            export_peft_to_lora_gguf(
                policy, lora, manifest=self.manifest, base_gguf=base, lora_dtype="f16"
            )
        plan = _ls.plan_llama_server_offload(
            base,
            vram_limit_gb=self.gpu.vram_limit_gb,
            baseline_used_gib=_used_gib(),
            context=context,
            parallel=1,
            gpu_free_bytes=torch.cuda.mem_get_info()[0],
            manifest_paths=shards,
            server_bin=program,
        )
        port = _rp.find_free_local_port()
        cmd = _ls.build_llama_server_rollout_cmd(
            program,
            base,
            port=port,
            context=context,
            parallel=1,
            lora_gguf=lora,
            offload_flags=plan["flags"],
            threads=plan.get("cpu_threads"),
        )
        log = self.gpu.work_dir / f"round_{number:04d}_llama_server.log"
        with (
            _gpu_empty_afterwards(),
            _ls.start_llama_server(
                cmd, port=port, cwd=program.parent, log_path=log, cuda_visible_devices=self.gpu.card
            ) as server,
        ):
            _ls.wait_llama_server_ready(server, timeout_s=900.0, poll_interval_s=0.5)
            self._url = server.base_url
            yield

    def _complete(self, prompt_ids: list[int], **request: Any) -> dict[str, Any]:
        body = {
            "prompt": prompt_ids,
            "cache_prompt": False,
            "samplers": ["temperature"],
            "repeat_penalty": 1.0,
            "return_tokens": True,
            **request,
            "seed": request["seed"] & 0x7FFFFFFF,
        }
        return _ls.llama_server_post_json(self._url, "/completion", body, timeout_s=600.0)

    def answer(
        self, prompt_ids: list[int], *, max_tokens: int, temperature: float, seed: int
    ) -> tuple[list[int], str, bool]:
        if max_tokens <= 0:
            return [], "", False
        body = self._complete(prompt_ids, n_predict=max_tokens, temperature=temperature, seed=seed)
        ids = [int(t) for t in body["tokens"]]
        text = body.get("content") or self.tokenizer.decode(ids, skip_special_tokens=True)
        return ids, str(text), str(body.get("stop_type") or "").lower() in ("eos", "word")

    def generate(
        self, prompts: Sequence[list[int]], sampling: Mapping[str, Any]
    ) -> list[list[tuple[Any, ...]]]:
        first = self.seed + self._round * 100003
        opts = {
            "n_predict": sampling["max_tokens"],
            "temperature": sampling["temperature"],
            "n_probs": 1,
            "post_sampling_probs": True,
        }
        groups: list[list[tuple[Any, ...]]] = []
        for place, prompt_ids in enumerate(prompts):
            group = []
            for index in range(sampling["n"]):
                reply = self._complete(prompt_ids, **opts, seed=first + place * 1009 + index * 17)
                ids, lp, text, finish = _ls.parse_llama_server_completion_logprobs(reply)
                decoded = text or self.tokenizer.decode(ids, skip_special_tokens=True)
                group.append((ids, lp, decoded, str(finish or "")))
            groups.append(group)
        return groups


@dataclasses.dataclass
class SequentialJudge:
    """Grades a round with a judge model that takes the GPU after the policy server left it."""

    gpu: LentGpu
    model: str
    revision: str | None
    reasoning_effort: str | None
    settings: Mapping[str, Any]

    def grade(
        self, prompts: list[Any], texts: list[str], answers: list[str | None], number: int
    ) -> list[float | None]:
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

        def post(url: str, payload: Mapping[str, Any], _headers: Any, timeout: float) -> Any:
            return (
                LoopbackHTTPClient(url, timeout=timeout, max_retries=0)
                .post(url, json_body={**payload, **extra})
                .json()
            )

        with self.gpu.vllm(
            self.model,
            _JUDGE,
            f"round_{number:04d}_judge_vllm.log",
            **self.settings,
            revision=self.revision,
        ) as url:
            cfg = JudgeConfig(
                model=_JUDGE,
                base_url=f"{url}/v1",
                api_key="EMPTY",
                max_tokens=256,
                timeout=120.0,
                max_retries=1,
                max_concurrency=8,
                provider_kind="vllm",
            )
            return [
                g.score
                for g in LLMJudge(cfg, transport=post).grade_batch_sync(
                    prompts, texts, answers=answers
                )
            ]


def _known_answer(row: Mapping[str, Any]) -> str | None:
    for key in _ANSWER_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


class _JudgedReward:
    __name__ = "judged_reward"

    def __init__(
        self, funcs: Sequence[Callable[..., Any]], weights: Sequence[float], vetoes: bool
    ) -> None:
        self.funcs = list(zip(funcs, weights, strict=True))
        self.vetoes = vetoes
        self.grades: list[float | None] = []

    def __call__(self, **kwargs: Any) -> list[float | None]:
        own: list[float | None] = [None] * len(kwargs["completions"])
        for func, weight in self.funcs:
            for i, value in enumerate(_gs.run_async(func(**kwargs))):
                if value is not None and math.isfinite(value):
                    own[i] = (own[i] or 0.0) + weight * float(value)
        return [self._fold(i, reward, kwargs) for i, reward in enumerate(own)]

    def _fold(self, i: int, reward: float | None, kwargs: Mapping[str, Any]) -> float | None:
        grade = self.grades[i]
        if self.vetoes:
            return None if reward is None else min(reward, reward * (grade or 0.0))
        if reward is None or grade is None:
            return grade if reward is None else reward
        checked = _known_answer({k: kwargs[k][i] for k in _ANSWER_KEYS if k in kwargs}) is not None
        return max(reward, grade) if checked and 0.0 <= reward <= 1.0 else 0.5 * (reward + grade)


class _StopAfterRound(TrainerCallback):
    def __init__(self, last_step: int) -> None:
        self.last_step = last_step

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step >= self.last_step:
            raise ActuatorRefusal(
                f"training.stop_after_round is already reached at step {state.global_step}: raise "
                "or remove it to go on. Nothing was trained.",
                code="resume_unsupported",
            )

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.global_step >= self.last_step:
            control.should_save = True
            control.should_training_stop = True
        return control


@dataclasses.dataclass
class SwapOptions:
    """Stop-and-swap server options when sampling runs on a borrowed GPU."""

    backend: VllmPolicy | LlamaServerPolicy
    judge: SequentialJudge | None = None
    judge_model: str | None = None
    judge_vetoes: bool = False
    loss_type: str = "icepop"
    stop_after_round: int | None = None


# --- Canonical sync GRPO trainer (colocate / shared / compressed KV / stop-and-swap) ---


class SwapGRPOTrainer(GRPOTrainer):
    """Unified sync ``GRPOTrainer``: colocated/shared fast path and stop-and-swap rollouts."""

    leaves_out_zero_rows = True

    def __init__(
        self,
        *args: Any,
        rollout_kv_cache: str | None = None,
        swap: SwapOptions | None = None,
        reward_funcs: Any = None,
        **kwargs: Any,
    ) -> None:
        self._weighed: dict[str, Any] | None = None
        self._kv_cache = normalize_kv_cache_mode(rollout_kv_cache)
        self.swap = swap
        self._rows: list[Mapping[str, Any]] = []
        self._judged: _JudgedReward | None = None
        if swap is not None:
            self.rollout_backend = swap.backend
            self.actuator_vllm_mode = "sequential" if swap.backend.kind == "vllm" else None
            cfg = kwargs.get("args")
            if swap.judge is not None and reward_funcs is not None:
                weights = (cfg.reward_weights if cfg else None) or [1.0] * len(reward_funcs)
                self._judged = _JudgedReward(reward_funcs, weights, swap.judge_vetoes)
                if cfg is not None:
                    cfg.reward_weights = None
                reward_funcs = [self._judged]
            kwargs["rollout_func"] = self._rollout
        if reward_funcs is not None:
            kwargs["reward_funcs"] = reward_funcs
        super().__init__(*args, **kwargs)
        if swap is not None:
            self._loss_cfg = _gs.build_off_policy_loss_config(self.args, swap.loss_type)
            if swap.stop_after_round is not None:
                self.add_callback(_StopAfterRound(swap.stop_after_round * self.num_iterations))
            return
        if self._kv_cache is not None and (
            self.use_vllm or self.use_transformers_continuous_batching
        ):
            self._refuse_kv_cache("vLLM or continuous batching")
        engine = getattr(self, "vllm_generation", None)
        if (
            type(engine) is VLLMGeneration
            and engine.mode == "colocate"
            and not (engine.enable_sleep_mode or engine._dist.is_zero3 or engine._dist.is_fsdp)
            and is_peft_model(engine.model)
        ):
            engine.__class__ = _FoldingGeneration
        self._random_forward = _is_random(self.model)
        self._is_moe = is_moe_model(self.model)

    @property
    def actuator_sequential(self) -> dict[str, Any]:
        if self.swap is None:
            raise AttributeError("actuator_sequential is only populated in swap mode")
        done = self.state.global_step // self.num_iterations
        stop = self.swap.stop_after_round
        kept = ("reward", "reward_std", "loss", "kl", "entropy")
        return {
            "vllm_mode": self.actuator_vllm_mode,
            "rollout_backend": self.rollout_backend.kind,
            "loss_type": self.swap.loss_type,
            "judge_model": self.swap.judge_model,
            "completed_rounds": done,
            "global_step": self.state.global_step,
            "stopped_after_round": done if stop is not None and done >= stop else None,
            "rounds": [
                {
                    "round": math.ceil(e["step"] / self.num_iterations),
                    "global_step": e["step"],
                    **{k: v for k, v in e.items() if k in kept or k.startswith("async/")},
                }
                for e in self.state.log_history
                if "reward" in e
            ],
        }

    def train(self, *args: Any, **kwargs: Any) -> Any:
        stream = layer_stream_handle(self.model) if self.swap is not None else None
        if stream is None:
            return super().train(*args, **kwargs)
        before = stream.set_refuse_generate(True)
        try:
            return super().train(*args, **kwargs)
        finally:
            stream.set_refuse_generate(before)

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        super()._save(output_dir, state_dict)
        if self.swap is not None:
            _gs.write_gguf_manifest(self.model, Path(output_dir or self.args.output_dir))

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        if self.swap is not None:
            self._rows = inputs
            out = super()._generate_and_score_completions(inputs)
            if math.isnan(self._metrics["train" if self.model.training else "eval"]["reward"][-1]):
                raise RuntimeError("No reward function scored any completion of this round.")
            return out
        period = self.args.steps_per_generation * self.num_iterations
        skip = (
            self.use_vllm
            and self.vllm_importance_sampling_correction
            and self.args.gradient_accumulation_steps % period == 0
            and not self._random_forward
        )
        if skip:
            self.vllm_importance_sampling_correction = False
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            if skip:
                self.vllm_importance_sampling_correction = True

    def _rollout(self, prompts: list[Any], _trainer: Any) -> dict[str, list[Any]]:
        each = self.num_generations if self.model.training else self.num_generations_eval
        prompt_ids = [list(ids) for ids in self._tokenize_prompts(prompts)[0][::each]]
        sampling = {
            "n": each,
            "max_tokens": self.max_completion_length,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p or 0.0,
            "repetition_penalty": self.repetition_penalty,
        }
        number = self.state.global_step // self.num_iterations + 1
        server = self.rollout_backend
        policy = server.gpu.work_dir / f"round_{number:04d}"
        try:
            unwrapped = self.accelerator.unwrap_model(self.model)
            if is_peft_model(unwrapped):
                rank = _gs.validate_lora_for_vllm(unwrapped) if server.kind == "vllm" else 0
                _gs.save_active_adapter_only(unwrapped, policy)
                _gs.write_gguf_manifest(unwrapped, policy)
                exported: tuple[Path | None, int | None] = (policy, rank)
            elif self.state.global_step == 0:
                exported = (None, None)
            else:
                self._save(str(policy))
                exported = (policy, None)
            with trainer_paused(self.model, self.optimizer, self.ref_model):
                with server.serving(*exported, number):
                    made = [s for group in server.generate(prompt_ids, sampling) for s in group]
                if self._judged is not None:
                    self._judged.grades = self.swap.judge.grade(
                        prompts,
                        [s[2] for s in made],
                        [_known_answer(row) for row in self._rows],
                        number,
                    )
        finally:
            shutil.rmtree(policy, ignore_errors=True)
        empty = ([self.eos_token_ids[0]], [None])
        pairs = [(s[0], s[1]) if s[0] else empty for s in made]
        return {
            "prompt_ids": [ids for ids in prompt_ids for _ in range(each)],
            "completion_ids": [ids for ids, _ in pairs],
            "logprobs": [lp for _, lp in pairs],
            "finish_reason": [s[3] for s in made],
            "truncated": [s[3] == "length" for s in made],
        }

    def _compute_loss(self, model: Any, inputs: dict[str, Any]) -> Any:
        if self.swap is not None:
            return self._compute_swap_loss(model, inputs)
        inputs = dict(inputs)
        share = self._leave_out_zero_rows(inputs) if self.leaves_out_zero_rows else 1.0
        if (
            self.use_vllm
            and self.vllm_importance_sampling_correction
            and "importance_sampling_ratio" not in inputs
        ):
            self._weighed = inputs
        try:
            return super()._compute_loss(model, inputs) * share
        finally:
            self._weighed = None

    def _compute_swap_loss(self, model: Any, inputs: dict[str, Any]) -> Any:
        ids = inputs["completion_ids"]
        sampled = inputs["sampling_per_token_logps"]
        mask = inputs["completion_mask"].bool() & torch.isfinite(sampled)
        logps, entropy, aux = self._get_per_token_logps_and_entropies(
            model,
            torch.cat([inputs["prompt_ids"], ids], dim=1),
            torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1),
            ids.size(1),
            compute_entropy=True,
            compute_aux_loss=self.aux_loss_enabled,
        )
        mode = "train" if self.model.training else "eval"
        window = self.current_gradient_accumulation_steps if mode == "train" else 1
        if self._loss_cfg.loss_type == "dr_grpo":
            tokens = float(len(ids) * self.max_completion_length * window)
        else:
            share = window / self.args.steps_per_generation if mode == "train" else 1.0
            tokens = inputs["num_items_in_batch"].clamp(min=1.0) * share
        loss, metrics = _gs.compute_off_policy_loss(
            logps,
            sampled,
            inputs["advantages"],
            mask,
            dataclasses.replace(self._loss_cfg, beta=self.beta),
            ref_logps=inputs.get("ref_per_token_logps"),
            normalizer=tokens,
        )
        if entropy is not None:
            total = (entropy * mask).sum()
            loss = loss - self.entropy_coef * total / tokens
            metrics["entropy"] = float(total / mask.sum().clamp(min=1))
        if aux is not None:
            loss = loss + self.router_aux_loss_coef * aux / window
        _gs.record_off_policy_metrics(self._metrics[mode], metrics, plain=("kl", "entropy"))
        return loss

    def _get_per_token_logps_and_entropies(self, *args: Any, **kwargs: Any) -> Any:
        out = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if self._weighed is not None:
            batch = self._weighed
            self._weighed = None
            batch["importance_sampling_ratio"] = self._sampling_weights(out[0].detach(), batch)
        return out

    def _sampling_weights(self, logps: Any, batch: Mapping[str, Any]) -> Any:
        mask = active_mask(batch)
        sampled = batch["sampling_per_token_logps"]
        gap = torch.nan_to_num((logps - sampled) * mask, nan=0.0)
        level, _, kind = self.vllm_importance_sampling_mode.partition("_")
        weights = torch.exp(gap.sum(dim=-1, keepdim=True) if level == "sequence" else gap)
        lo = self.vllm_importance_sampling_clip_min
        hi = self.vllm_importance_sampling_clip_max
        if kind == "truncate":
            weights = torch.clamp(weights, min=lo, max=hi)
        else:
            lo = -torch.inf if lo is None else lo
            hi = torch.inf if hi is None else hi
            weights = weights.masked_fill((weights < lo) | (weights > hi), 0.0)
        held = mask.bool()
        each = weights.flatten() if level == "sequence" else weights[held]
        each = each if each.numel() else gap.new_zeros(1)
        _, drift = _gs.rollout_drift(logps, sampled, held)
        gather = self.accelerator.gather
        metrics = self._metrics["train" if self.model.training else "eval"]
        for name, value in (
            (
                "sampling_logp_difference/mean",
                gather(gap.new_tensor(drift["mismatch_mean"])).mean(),
            ),
            ("sampling_logp_difference/max", gather(gap.new_tensor(drift["mismatch_max"])).max()),
            ("importance_sampling_ratio/min", nanmin(gather(each.min()))),
            ("importance_sampling_ratio/mean", gather(each.mean()).nanmean()),
            ("importance_sampling_ratio/max", nanmax(gather(each.max()))),
            ("kl_sample_train", gather(gap.new_tensor(drift["kl_sample_train"])).mean()),
            ("pre_rs_token_count", gather(gap.new_tensor(drift["pre_rs_token_count"])).sum()),
        ):
            metrics[f"sampling/{name}"].append(value.item())
        return weights

    def _leave_out_zero_rows(self, inputs: dict[str, Any]) -> Any:
        if (
            self.beta != 0.0
            or self.loss_type not in _ROW_LOSSES
            or self.top_entropy_quantile != 1.0
            or self._entropy_bonus_enabled
            or self.aux_loss_enabled
            or self.is_deepspeed_enabled
            or self.is_fsdp_enabled
            or any(key in inputs for key in _IMAGE_KEYS)
            or self._random_forward
            or self._is_moe
        ):
            return 1.0
        rows = len(inputs["advantages"])
        kept = (inputs["advantages"].reshape(rows, -1) != 0).any(dim=1).nonzero().squeeze(1)
        if len(kept) == rows:
            return 1.0
        kept = kept if len(kept) else kept.new_zeros(1)
        mask = active_mask(inputs)
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor) and value.dim() and len(value) == rows:
                inputs[key] = value.index_select(0, kept)
        if self.loss_type == "dapo":
            return 1.0
        if self.loss_type == "bnpo":
            return mask.index_select(0, kept).sum().clamp(min=1.0) / mask.sum().clamp(min=1.0)
        return len(kept) / rows

    def _refuse_kv_cache(self, why: str) -> None:
        raise ActuatorRefusal(
            f"rollout_kv_cache={self._kv_cache!r} is incompatible with {why}.", code="incompatible"
        )

    def _generate_single_turn(
        self,
        prompt_ids: Any,
        images: Any,
        multimodal_fields: Any,
        num_generations: int,
        has_tool_images: bool = False,
    ) -> tuple[Any, ...]:
        args = (prompt_ids, images, multimodal_fields, num_generations, has_tool_images)
        if self.use_vllm:
            return super()._generate_single_turn(*args)
        if is_layer_streamed(self.model):
            raise ActuatorRefusal(
                "Naive HF generate() through layer_stream is refused; use SwapGRPOTrainer.",
                code="compat_conflict",
            )
        with self.accelerator.autocast():
            if self._kv_cache is None:
                return super()._generate_single_turn(*args)
            if images or has_tool_images or any((multimodal_fields or {}).values()):
                self._refuse_kv_cache("images")
            return self._generate_compressed(prompt_ids, num_generations)

    def _generate_compressed(
        self, prompt_ids: Sequence[list[int]], num_generations: int
    ) -> tuple[Any, ...]:
        groups = _kv.partition_equal_length_groups(
            prompt_ids, max_group_size=num_generations, by_identity=True
        )
        rounds = len(groups)
        if self._dist.is_fsdp or self._dist.is_zero3:
            if self.tools:
                self._refuse_kv_cache("tools under FSDP or ZeRO-3")
            rounds = int(
                self.accelerator.gather(torch.tensor(rounds, device=self.accelerator.device)).max()
            )
        model = self.accelerator.unwrap_model(self.model)
        out: list[Any] = [None] * len(prompt_ids)
        rest: tuple[Any, ...] = ()
        multiple = self.pad_to_multiple_of
        self.pad_to_multiple_of = None
        try:
            with _kv.scoped_compressed_kv_attention(model):
                for number in range(rounds):
                    group = groups[number % len(groups)]
                    cache = _kv.CompressedKVCache(mode=self._kv_cache, model=model)
                    using = {_kv.cache_generate_kwarg(model): cache, "cache_implementation": None}
                    model.generate = functools.partial(type(model).generate, model, **using)
                    made, *rest = super()._generate_single_turn(
                        [prompt_ids[i] for i in group], None, {}, num_generations
                    )
                    if number < len(groups):
                        for index, ids in zip(group, made, strict=True):
                            out[index] = ids
        finally:
            self.pad_to_multiple_of = multiple
            vars(model).pop("generate", None)
        return out, *rest


ActuatorGRPOTrainer = SwapGRPOTrainer


def _context_length(model: str, wanted: int) -> int:
    try:
        config = memory.read_config(model, read_hub=False)
    except (OSError, ValueError, KeyError, RuntimeError):
        return wanted
    for part in (config, config.get("text_config") or {}):
        for key in _CONTEXT_KEYS:
            bound = part.get(key)
            if isinstance(bound, int) and not isinstance(bound, bool) and bound > 0:
                return min(wanted, bound)
    return wanted


def _judge(settings: Any, policy: str, context: int, gpu: LentGpu, serve: dict[str, Any]) -> Any:
    named = settings.sequential_judge_model
    if named is None:
        return None
    named = full_judge_name(named)
    validate_judge_against_policy(
        named, policy, allow_smaller_judge=True, context="training.sequential_judge_model"
    )
    path = str(pinned_snapshot(named, HF_WEIGHTS))
    rev = hub_source(named)[1] if not Path(path).exists() else None
    opts = {
        **serve,
        "max_model_len": _context_length(path, context),
        "gpu_memory_utilization": min(0.85, serve["gpu_memory_utilization"]),
    }
    return SequentialJudge(gpu, path, rev, settings.sequential_judge_reasoning_effort, opts)


def swap_grpo(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    args: dict[str, Any],
    extra: dict[str, Any],
    *,
    streamed_gguf: bool,
) -> type[SwapGRPOTrainer]:
    """Fill ``args`` and ``extra`` for :class:`SwapGRPOTrainer`: vLLM, or llama-server for GGUF."""
    if extra.get("environment_factory") is not None or extra.get("tools") is not None:
        raise ActuatorRefusal(
            "Sequential/streamed GRPO does not support multi-turn env or tools.",
            code="compat_conflict",
        )
    s = recipe.trainer_settings
    given = recipe.trainer_args
    loss = _gs.resolve_off_policy_loss_type(args)
    if args.get("generation_batch_size"):
        bs = int(args.get("per_device_train_batch_size") or 8)
        args["gradient_accumulation_steps"] = max(1, int(args.pop("generation_batch_size")) // bs)
    args.pop("vllm_mode", None)
    args["use_vllm"] = False
    made = int(args.get("max_completion_length") or s.max_length or 512)
    prompt = int(given.get("max_prompt_length") or args.get("max_prompt_length") or 0)
    context = max(2048, made * 2 + 1024, int(s.max_length or 0), prompt + made)
    gpu = LentGpu(
        Path(str(args.get("output_dir") or ".")) / "_sequential_work",
        f"GPU-{torch.cuda.get_device_properties().uuid}",
        vram_limit_gib(s.vram_limit_gb),
    )
    judge = None
    if streamed_gguf:
        manifest = getattr(model, "_actuator_gguf_manifest", None)
        gguf = (
            manifest.base_gguf_paths[0] if manifest else Path(recipe.model, recipe.gguf_file or "")
        )
        seed = int(args.get("seed", recipe.run.seed) or 42)
        backend: Any = LlamaServerPolicy(
            gpu, Path(gguf).expanduser().absolute(), manifest, tokenizer, context, seed
        )
    else:
        source = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
        context = int(given.get("vllm_max_model_length") or context)
        serve = {
            "gpu_memory_utilization": float(given.get("vllm_gpu_memory_utilization", 0.85)),
            "max_model_len": _context_length(source, context),
            "max_num_seqs": 16,
            "enforce_eager": bool(given.get("vllm_enforce_eager", False)),
            "cudagraph_mode": "PIECEWISE",
            "trust_remote_code": bool(recipe.model_args.get("trust_remote_code", False)),
        }
        rev = None if Path(source).exists() else hub_source(recipe.model)[1]
        backend = VllmPolicy(gpu, source, rev, tokenizer, serve)
        judge = _judge(s, str(recipe.model), context, gpu, serve)
    args.setdefault("vllm_importance_sampling_clip_max", 10.0)
    extra["swap"] = SwapOptions(
        backend,
        judge,
        s.sequential_judge_model,
        veto_requested(recipe.transform),
        loss,
        s.stop_after_round,
    )
    return SwapGRPOTrainer
