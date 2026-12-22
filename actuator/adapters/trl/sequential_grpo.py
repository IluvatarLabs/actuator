"""Single-GPU stop-and-swap sequential GRPO trainer (``training.vllm_mode: sequential``).

Implements time-sliced 1-GPU GRPO with pluggable :class:`RolloutBackend` implementations
(managed vLLM via :mod:`actuator.runtime.vllm_server` and GGUF LoRA rollouts via
:mod:`actuator.runtime.llama_server`) and reusable :func:`pause_trainer_for_rollout` /
:func:`resume_trainer_after_rollout` hooks. Pure stdlib/Python at import time (zero torch).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.trl._grpo_shared import (
    GenerationOutput,
    _call_reward_func,
    _parse_logprob_token_id_list,
    _parse_vllm_choice,
    _resolve_awaitable,
    _validate_raw_vllm_choice,
    validate_lora_for_vllm as _validate_sequential_lora_for_vllm,
)
from actuator.adapters.trl._seq_grpo_ckpt import (
    _cleanup_transient_lora_dirs,
    _compute_sequential_advantages,
    _export_policy_for_rollout,
    _is_exportable_callback,
    _load_sharded_full_weights,
    _publish_staged_dir_atomic,
    _restore_exportable_callbacks,
    _restore_from_checkpoint,
    _rotate_checkpoints,
    _save_native_full_weights,
    _save_round_checkpoint,
    _should_save_sequential_checkpoint,
    _snapshot_exportable_callbacks,
    _tensor_storage_key,
    _validate_full_weight_coverage,
)
from actuator.adapters.trl._seq_grpo_gpu import (
    SEQUENTIAL_STATE_FILENAME,
    PauseHook,
    ResumeHook,
    RolloutBackend,
    SequentialRolloutRequest,
    SequentialRolloutResult,
    TrainerPauseState,
    _extract_reference_answer,
    _get_layer_stream_handle,
    _has_bnb_quant_state,
    _has_prevent_device_move,
    _judge_max_model_len,
    _move_bnb_aware,
    _nvml_cuda_uuid,
    _query_gpu_compute_pids_with_status,
    _query_pid_gpu_used_gib,
    _resolve_model_exec_device,
    _teardown_is_verified_clear,
    _verify_backend_stop,
    load_sequential_state,
    pause_trainer_for_rollout,
    query_gpu_compute_pids,
    query_gpu_used_gib,
    resolve_physical_gpu_identity,
    resume_trainer_after_rollout,
    save_sequential_state,
    verify_gpu_vram_clear,
)
from actuator.adapters.trl._seq_grpo_trainer import (
    _build_off_policy_loss_config,
    _compute_sequential_mb_loss,
    _run_off_policy_update,
    _run_sequential_train_impl,
    _score_rollouts,
)
from actuator.runtime._process import (
    find_free_local_port,
    loopback_post_json,
    query_gpu_mem_bytes_nvidia_smi,
    tail_log_file,
)
from actuator.runtime.llama_server import (
    LlamaServerHandle,
    build_llama_server_rollout_cmd,
    llama_server_post_json,
    parse_llama_server_completion_logprobs,
    plan_llama_server_offload,
    resolve_complete_gguf_shards,
    resolve_llama_server_bin,
    start_llama_server,
    stop_llama_server,
    wait_llama_server_ready,
)
from actuator.runtime.vllm_server import (
    VllmLoraConfig,
    VllmServerConfig,
    VllmServerHandle,
    build_vllm_serve_cmd,
    clamp_vllm_gpu_utilization,
    start_vllm_server,
    stop_vllm_server,
    wait_vllm_ready,
)

logger = logging.getLogger(__name__)
__all__ = [
    "LlamaServerRolloutBackend",
    "ManagedLocalVLLMServer",
    "ManagedVLLMRolloutBackend",
    "PauseHook",
    "ResumeHook",
    "RolloutBackend",
    "SEQUENTIAL_STATE_FILENAME",
    "SequentialGRPOConfig",
    "SequentialJudgeResult",
    "SequentialJudgeRunner",
    "SequentialRolloutRequest",
    "SequentialRolloutResult",
    "TrainerPauseState",
    "get_sequential_grpo_trainer_class",
    "load_sequential_state",
    "pause_trainer_for_rollout",
    "query_gpu_compute_pids",
    "query_gpu_used_gib",
    "resolve_physical_gpu_identity",
    "resume_trainer_after_rollout",
    "save_sequential_state",
    "verify_gpu_vram_clear",
]

_SCORE_RE = re.compile(
    r"SCORE\s*[:=]\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*/\s*10(?:\.0+)?)?", re.IGNORECASE
)
_BARE_SCORE_LINE_RE = re.compile(r"^\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*/\s*10(?:\.0+)?)?\s*$")
_VERDICT_RE = re.compile(r"VERDICT\s*[:=]\s*(CORRECT|INCORRECT|YES|NO|PASS|FAIL)", re.IGNORECASE)
_SEQUENTIAL_TRAINER_CLS_CACHE: type[Any] | None = None
_REEXPORTS = (
    _call_reward_func,
    _cleanup_transient_lora_dirs,
    _compute_sequential_advantages,
    _get_layer_stream_handle,
    _has_bnb_quant_state,
    _has_prevent_device_move,
    _is_exportable_callback,
    _load_sharded_full_weights,
    _move_bnb_aware,
    _parse_logprob_token_id_list,
    _publish_staged_dir_atomic,
    _query_gpu_compute_pids_with_status,
    _resolve_awaitable,
    _resolve_model_exec_device,
    _restore_exportable_callbacks,
    _rotate_checkpoints,
    _save_native_full_weights,
    _should_save_sequential_checkpoint,
    _snapshot_exportable_callbacks,
    _tensor_storage_key,
    _validate_full_weight_coverage,
    _validate_sequential_lora_for_vllm,
)


def _stop_managed_process(
    owner: Any,
    stop_fn: Callable[..., Any],
    *,
    grace_s: float,
    verify_vram: bool,
    allowed_pids: Collection[int] | None,
    vram_tolerance_gib: float,
) -> dict[str, Any]:
    """Shared stop-and-verify teardown used by managed vLLM and GGUF rollout backends."""
    handle = owner._handle
    was_spawned = owner._spawned
    owner._handle = None
    owner.proc = None
    owner._pgid = None
    if not was_spawned and handle is None:
        if not owner._ever_spawned:
            return {
                "gpu_index": owner.gpu_index,
                "leaked_pids": [],
                "cleared": True,
                "verified": True,
                "spawned": False,
            }
        if owner._stop_result is not None:
            return dict(owner._stop_result)
        return {
            "gpu_index": owner.gpu_index,
            "leaked_pids": None,
            "cleared": False,
            "verified": False,
        }
    if handle is not None:
        stop_fn(handle, grace_s=float(grace_s))
    owner._spawned = False
    result = _verify_backend_stop(
        owner.gpu_index,
        owner.gpu_uuid,
        owner._baseline_used_gib,
        owner._preexisting_gpu_pids,
        verify_vram=verify_vram,
        allowed_pids=allowed_pids,
        vram_tolerance_gib=vram_tolerance_gib,
    )
    owner._stop_result = result
    return result


class ManagedLocalVLLMServer:
    """Lifecycle manager for a loopback-only single-GPU vLLM subprocess with clean teardown."""

    def __init__(
        self,
        *,
        model: str,
        served_model_name: str,
        revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        port: int = 0,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        vram_limit_gb: float | None = None,
        max_num_seqs: int = 16,
        enable_lora: bool = False,
        max_lora_rank: int = 32,
        lora_dir: Path | None = None,
        lora_name: str = "active_lora",
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        logprobs_mode: str | None = "processed_logprobs",
        python_exe: str | None = None,
        log_path: Path | None = None,
        extra_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        from actuator.recipes.hardware import vram_limit_gib

        self.model = str(model)
        self.revision = str(revision).strip() if revision else None
        self.served_model_name = str(served_model_name)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.port = int(port) if int(port) > 0 else find_free_local_port("127.0.0.1")
        self.max_model_len = int(max_model_len)
        self.requested_gpu_memory_utilization = float(gpu_memory_utilization)
        self.effective_gpu_memory_utilization = self.requested_gpu_memory_utilization
        self.vram_limit_gb = vram_limit_gib(vram_limit_gb)
        self.max_num_seqs = int(max_num_seqs)
        self.enable_lora = bool(enable_lora)
        self.max_lora_rank = int(max_lora_rank)
        self.lora_dir = Path(lora_dir) if lora_dir is not None else None
        self.lora_name = str(lora_name)
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.logprobs_mode = str(logprobs_mode).strip() if logprobs_mode else None
        self.python_exe = str(python_exe or sys.executable)
        self.log_path = Path(log_path) if log_path is not None else Path("vllm_sequential.log")
        self.extra_args = tuple(str(a) for a in extra_args)
        self.extra_env = dict(extra_env or {})
        self.proc: Any = None
        self._handle: VllmServerHandle | None = None
        self._pgid: int | None = None
        self._spawned = self._ever_spawned = False
        self._stop_result: dict[str, Any] | None = None
        self._baseline_used_gib: float | None = None
        self._preexisting_gpu_pids: set[int] = set()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_command(self) -> list[str]:
        from actuator.recipes.schema import hub_source

        self.effective_gpu_memory_utilization = clamp_vllm_gpu_utilization(
            self.requested_gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
        )
        model_arg = self.model
        rev_arg = self.revision
        if not Path(model_arg).expanduser().exists():
            parsed_repo, parsed_rev = hub_source(model_arg)
            model_arg = parsed_repo
            rev_arg = rev_arg or parsed_rev
        lora_cfg = None
        if self.enable_lora:
            mods = (
                (f"{self.lora_name}={self.lora_dir.resolve()}",)
                if (self.lora_dir and self.lora_dir.is_dir())
                else ()
            )
            lora_cfg = VllmLoraConfig(
                enable=True, max_lora_rank=self.max_lora_rank, max_loras=2, lora_modules=mods
            )
        cmd, _, _ = build_vllm_serve_cmd(
            VllmServerConfig(
                model=model_arg,
                host="127.0.0.1",
                port=self.port,
                entrypoint="openai_api",
                python_exe=self.python_exe,
                revision=rev_arg,
                served_model_name=self.served_model_name,
                gpu_memory_utilization=self.effective_gpu_memory_utilization,
                max_model_len=self.max_model_len,
                max_num_seqs=self.max_num_seqs,
                enforce_eager=self.enforce_eager,
                cudagraph_mode=self.cudagraph_mode,
                trust_remote_code=self.trust_remote_code,
                logprobs_mode=self.logprobs_mode,
                lora=lora_cfg,
                extra_args=self.extra_args,
            )
        )
        return cmd

    def _tail_log(self, lines: int = 40) -> str:
        return tail_log_file(self.log_path, lines=lines)

    def start(
        self, *, health_timeout_s: float = 600.0, baseline_used_gib: float | None = None
    ) -> str:
        self._baseline_used_gib = (
            baseline_used_gib
            if baseline_used_gib is not None
            else query_gpu_used_gib(self.gpu_index, gpu_uuid=self.gpu_uuid)[0]
        )
        self._preexisting_gpu_pids = set(
            query_gpu_compute_pids(self.gpu_index, gpu_uuid=self.gpu_uuid) or ()
        )
        self._spawned = self._ever_spawned = False
        self._stop_result = None
        self._pgid = None
        cmd = self.build_command()
        cuda_vis = None if os.environ.get("CUDA_VISIBLE_DEVICES") else str(self.gpu_index)
        logger.info(
            "Starting sequential vLLM on GPU %d (port=%d, util=%.3f, cudagraph=%s, lora=%s)",
            self.gpu_index,
            self.port,
            self.effective_gpu_memory_utilization,
            "EAGER" if self.enforce_eager else self.cudagraph_mode,
            self.lora_dir,
        )
        try:
            handle = start_vllm_server(
                cmd,
                port=self.port,
                host="127.0.0.1",
                env=self.extra_env,
                cuda_visible_devices=cuda_vis,
                log_path=self.log_path,
            )
            self._handle = handle
            self.proc = handle.proc
            self._pgid = handle.pgid
            self._spawned = self._ever_spawned = True
            wait_vllm_ready(handle, timeout_s=float(health_timeout_s), poll_interval_s=1.5)
            logger.info("Sequential vLLM healthy at %s", self.base_url)
            if self.enable_lora and self.lora_dir is not None and self.lora_dir.is_dir():
                return self.lora_name
            return self.served_model_name
        except BaseException:
            if self._spawned:
                self.stop(verify_vram=True)
            raise

    def stop(
        self,
        *,
        grace_s: float = 25.0,
        verify_vram: bool = True,
        allowed_pids: Collection[int] | None = None,
        vram_tolerance_gib: float = 1.5,
    ) -> dict[str, Any]:
        return _stop_managed_process(
            self,
            stop_vllm_server,
            grace_s=grace_s,
            verify_vram=verify_vram,
            allowed_pids=allowed_pids,
            vram_tolerance_gib=vram_tolerance_gib,
        )


class ManagedVLLMRolloutBackend:
    """Default :class:`RolloutBackend` spawning a fresh single-GPU vLLM server per round."""

    def __init__(
        self,
        *,
        base_model: str,
        tokenizer: Any,
        work_dir: Path,
        base_revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        vram_limit_gb: float | None = None,
        max_num_seqs: int = 16,
        max_lora_rank: int = 32,
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        request_timeout_s: float = 180.0,
        concurrency: int = 8,
        health_timeout_s: float = 600.0,
    ) -> None:
        self.base_model = str(base_model)
        self.base_revision = base_revision
        self.tokenizer = tokenizer
        self.work_dir = Path(work_dir)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.vram_limit_gb = vram_limit_gb
        self.max_num_seqs = int(max_num_seqs)
        self.max_lora_rank = int(max_lora_rank)
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.request_timeout_s = float(request_timeout_s)
        self.concurrency = max(1, int(concurrency))
        self.health_timeout_s = float(health_timeout_s)
        self._server: ManagedLocalVLLMServer | None = None
        self._served_model: str | None = None

    def start(
        self,
        *,
        policy_path: Path | None,
        is_lora: bool,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> None:
        use_local = policy_path is not None and not is_lora
        lora_dir = policy_path if (policy_path is not None and is_lora) else None
        server = ManagedLocalVLLMServer(
            model=str(policy_path) if use_local else self.base_model,
            revision=None if use_local else self.base_revision,
            served_model_name="actuator_seq_policy",
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            max_num_seqs=self.max_num_seqs,
            enable_lora=bool(is_lora and lora_dir is not None),
            max_lora_rank=self.max_lora_rank,
            lora_dir=lora_dir,
            lora_name=f"policy_r{round_idx:04d}",
            cudagraph_mode=self.cudagraph_mode,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
            logprobs_mode="processed_logprobs",
            log_path=self.work_dir / f"round_{round_idx:04d}_policy_vllm.log",
        )
        self._server = server
        self._served_model = server.start(
            health_timeout_s=self.health_timeout_s, baseline_used_gib=baseline_used_gib
        )

    def _generate_one(self, req: SequentialRolloutRequest) -> SequentialRolloutResult:
        if self._server is None or self._served_model is None:
            raise RuntimeError(
                "ManagedVLLMRolloutBackend.start() must be called before generate_batch()."
            )
        payload: dict[str, Any] = {
            "model": self._served_model,
            "prompt": list(req.prompt_token_ids),
            "n": int(req.num_generations),
            "max_tokens": int(req.max_tokens),
            "temperature": float(req.temperature),
            "top_p": float(req.top_p),
            "repetition_penalty": float(req.repetition_penalty),
            "logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if req.top_k is not None and int(req.top_k) != 0:
            payload["top_k"] = int(req.top_k)
        if req.min_p and float(req.min_p) > 0.0:
            payload["min_p"] = float(req.min_p)
        if req.stop:
            payload["stop"] = list(req.stop)
        body = loopback_post_json(
            f"{self._server.base_url}/v1/completions", payload, timeout=self.request_timeout_s
        )
        choices = body.get("choices") or []
        if len(choices) != int(req.num_generations):
            raise RuntimeError(
                (
                    f"Sequential vLLM returned {len(choices)} choices for prompt "
                    f"{req.prompt_index}, expected {req.num_generations}."
                )
            )
        generations = []
        for choice in choices:
            raw_ids, raw_lps = _validate_raw_vllm_choice(choice)
            gen = _parse_vllm_choice(choice, req.prompt_token_ids, tokenizer=self.tokenizer)
            if gen.token_ids != raw_ids or len(gen.logprobs) != len(raw_lps):
                raise RuntimeError(
                    f"Sequential vLLM choice parser altered validated counts "
                    f"(raw={len(raw_ids)}, parsed_ids={len(gen.token_ids)}, parsed_lps={len(gen.logprobs)})."
                )
            gen.token_ids = list(raw_ids)
            gen.logprobs = list(raw_lps)
            generations.append(gen)
        return SequentialRolloutResult(
            prompt_index=req.prompt_index,
            prompt_token_ids=list(req.prompt_token_ids),
            generations=generations,
            raw_prompt=req.raw_prompt,
            row=dict(req.row),
        )

    def generate_batch(
        self, requests: Sequence[SequentialRolloutRequest]
    ) -> list[SequentialRolloutResult]:
        if not requests:
            return []
        workers = min(self.concurrency, len(requests))
        if workers <= 1:
            return [self._generate_one(req) for req in requests]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return [fut.result() for fut in [pool.submit(self._generate_one, r) for r in requests]]

    def stop(self) -> dict[str, Any]:
        server = self._server
        self._server = None
        self._served_model = None
        if server is None:
            return {
                "gpu_index": self.gpu_index,
                "leaked_pids": [],
                "cleared": True,
                "verified": True,
                "spawned": False,
            }
        return server.stop(verify_vram=True)


class LlamaServerRolloutBackend:
    """Stop-and-swap :class:`RolloutBackend` launching Actuator's pinned GGUF server with LoRA."""

    def __init__(
        self,
        *,
        base_gguf: str | Path,
        tokenizer: Any,
        work_dir: Path,
        gguf_manifest: Any = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        max_model_len: int = 4096,
        vram_limit_gb: float | None = None,
        cpu_moe: int | bool | None = None,
        kv_quant: str | None = None,
        lora_dtype: str = "f16",
        tools_dir: Path | None = None,
        request_timeout_s: float = 600.0,
        health_timeout_s: float = 900.0,
        seed: int = 42,
        extra_args: Sequence[str] = (),
    ) -> None:
        from actuator.recipes.hardware import vram_limit_gib

        self.base_gguf = Path(os.path.abspath(os.path.expanduser(str(base_gguf))))
        self.tokenizer = tokenizer
        self.work_dir = Path(work_dir)
        self.gguf_manifest = gguf_manifest
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.max_model_len = max(512, int(max_model_len))
        self.vram_limit_gb = vram_limit_gib(vram_limit_gb)
        self.cpu_moe = cpu_moe
        self.kv_quant = kv_quant
        self.lora_dtype = str(lora_dtype or "f16").strip().lower()
        self.tools_dir = Path(tools_dir).expanduser().absolute() if tools_dir is not None else None
        self.request_timeout_s = float(request_timeout_s)
        self.health_timeout_s = float(health_timeout_s)
        self.seed = int(seed)
        self.extra_args = tuple(str(a) for a in extra_args)
        self.proc: Any = None
        self._handle: LlamaServerHandle | None = None
        self._pgid: int | None = None
        self._port: int | None = None
        self._log_path: Path | None = None
        self._spawned = self._ever_spawned = False
        self._stop_result: dict[str, Any] | None = None
        self._baseline_used_gib: float | None = None
        self._preexisting_gpu_pids: set[int] = set()
        self._round_idx = 0
        self._transient_lora_gguf: Path | None = None
        self._last_offload_plan: dict[str, Any] | None = None
        self.last_round_stats: dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        if self._port is None:
            raise RuntimeError("LlamaServerRolloutBackend is not running.")
        return f"http://127.0.0.1:{self._port}"

    def _tail_log(self, lines: int = 40) -> str:
        return tail_log_file(self._log_path, lines=lines)

    def _verified_base_gguf(self) -> Path:
        manifest_paths = getattr(self.gguf_manifest, "base_gguf_paths", ()) or ()
        shards = resolve_complete_gguf_shards(
            self.base_gguf, manifest_paths=manifest_paths, check_header=True
        )
        self.base_gguf = shards[0]
        return shards[0]

    def _resolve_lora_gguf(
        self, policy_path: Path | None, *, is_lora: bool, round_idx: int
    ) -> Path | None:
        if policy_path is None or not is_lora:
            return None
        p = Path(os.path.abspath(os.path.expanduser(str(policy_path))))
        if p.is_file() and p.suffix.lower() == ".gguf":
            return p
        if p.is_dir():
            from actuator.compress.lora_gguf import export_peft_to_lora_gguf

            verified_base = self._verified_base_gguf()
            self.work_dir.mkdir(parents=True, exist_ok=True)
            out_gguf = self.work_dir / f"round_{round_idx:04d}_rollout_adapter.gguf"
            export_peft_to_lora_gguf(
                p,
                out_gguf,
                manifest=self.gguf_manifest,
                base_gguf=verified_base,
                lora_dtype=self.lora_dtype,
            )
            self._transient_lora_gguf = out_gguf
            return out_gguf
        raise FileNotFoundError(
            f"LlamaServerRolloutBackend expected a PEFT directory or .gguf LoRA file, got {p}."
        )

    def start(
        self,
        *,
        policy_path: Path | None,
        is_lora: bool,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> None:
        self._round_idx = int(round_idx)
        self._transient_lora_gguf = None
        self.last_round_stats = {}
        self._baseline_used_gib = (
            baseline_used_gib
            if baseline_used_gib is not None
            else query_gpu_used_gib(self.gpu_index, gpu_uuid=self.gpu_uuid)[0]
        )
        self._preexisting_gpu_pids = set(
            query_gpu_compute_pids(self.gpu_index, gpu_uuid=self.gpu_uuid) or ()
        )
        self._spawned = self._ever_spawned = False
        self._stop_result = None
        self._pgid = None

        verified_base = self._verified_base_gguf()
        server_bin = resolve_llama_server_bin(tools_dir=self.tools_dir)
        lora_gguf = self._resolve_lora_gguf(policy_path, is_lora=is_lora, round_idx=round_idx)
        mem_info = query_gpu_mem_bytes_nvidia_smi(gpu_index=self.gpu_index, gpu_uuid=self.gpu_uuid)
        trainer_pid_gib = _query_pid_gpu_used_gib(
            os.getpid(), self.gpu_index, gpu_uuid=self.gpu_uuid
        )
        offload_plan = plan_llama_server_offload(
            verified_base,
            vram_limit_gb=self.vram_limit_gb,
            baseline_used_gib=trainer_pid_gib
            if trainer_pid_gib is not None
            else self._baseline_used_gib,
            context=self.max_model_len,
            parallel=1,
            gpu_free_bytes=mem_info[0] if mem_info is not None else None,
            cpu_moe=self.cpu_moe,
            kv_quant=self.kv_quant,
            manifest_paths=getattr(self.gguf_manifest, "base_gguf_paths", ()) or (),
            server_bin=server_bin,
        )
        self._last_offload_plan = offload_plan
        self._port = find_free_local_port("127.0.0.1")
        cmd = build_llama_server_rollout_cmd(
            server_bin,
            verified_base,
            port=self._port,
            context=self.max_model_len,
            parallel=1,
            lora_gguf=lora_gguf,
            kv_quant=self.kv_quant,
            offload_flags=offload_plan["flags"],
            threads=offload_plan.get("cpu_threads"),
            extra_args=self.extra_args,
        )
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self.work_dir / f"round_{round_idx:04d}_llama_server.log"
        cuda_vis = _nvml_cuda_uuid(self.gpu_uuid) or str(int(self.gpu_index))
        try:
            handle = start_llama_server(
                cmd,
                port=self._port,
                host="127.0.0.1",
                cwd=server_bin.parent,
                log_path=self._log_path,
                cuda_visible_devices=cuda_vis,
            )
            self._handle = handle
            self.proc = handle.proc
            self._pgid = handle.pgid
            self._spawned = self._ever_spawned = True
            boot_s = wait_llama_server_ready(
                handle, timeout_s=float(self.health_timeout_s), poll_interval_s=0.5
            )
            self.last_round_stats = {
                "backend": "llama_server",
                "startup_s": round(boot_s, 2),
                "offload_plan": dict(offload_plan),
                "lora_gguf": str(lora_gguf) if lora_gguf is not None else None,
                "predicted_tokens": 0,
                "predicted_ms": 0.0,
                "decode_tok_s": None,
            }
        except BaseException:
            if self._spawned:
                self.stop()
            raise

    def _generate_one_completion(
        self, req: SequentialRolloutRequest, *, gen_idx: int
    ) -> tuple[GenerationOutput, int, float]:
        if self.proc is None or self._port is None:
            raise RuntimeError(
                "LlamaServerRolloutBackend.start() must be called before generate_batch()."
            )
        gen_seed = (
            self.seed + self._round_idx * 100003 + req.prompt_index * 1009 + gen_idx * 17
        ) & 0x7FFFFFFF
        payload: dict[str, Any] = {
            "prompt": list(req.prompt_token_ids),
            "n_predict": int(req.max_tokens),
            "temperature": float(req.temperature),
            "samplers": ["temperature"],
            "repeat_penalty": 1.0,
            "return_tokens": True,
            "n_probs": 1,
            "post_sampling_probs": True,
            "cache_prompt": False,
            "seed": gen_seed,
        }
        if req.stop:
            payload["stop"] = list(req.stop)
        t0 = time.perf_counter()
        body = llama_server_post_json(
            self.base_url, "/completion", payload, timeout_s=self.request_timeout_s
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        token_ids, logprobs, text, finish_reason = parse_llama_server_completion_logprobs(body)
        if not text and token_ids and self.tokenizer is not None:
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        timings = body.get("timings")
        pred_n = len(token_ids)
        pred_ms = wall_ms
        if isinstance(timings, Mapping):
            raw_pn = timings.get("predicted_n")
            if isinstance(raw_pn, (int, float)) and raw_pn > 0:
                pred_n = int(raw_pn)
            raw_pms = timings.get("predicted_ms")
            if isinstance(raw_pms, (int, float)) and raw_pms > 0.0:
                pred_ms = float(raw_pms)
        return (
            GenerationOutput(
                prompt_token_ids=list(req.prompt_token_ids),
                token_ids=token_ids,
                logprobs=logprobs,
                text=text,
                finish_reason=finish_reason,
            ),
            pred_n,
            pred_ms,
        )

    def generate_eval_completion(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
        stop: Sequence[str] = (),
    ) -> tuple[list[int], str, bool]:
        if self.proc is None or self._port is None:
            raise RuntimeError(
                (
                    "LlamaServerRolloutBackend.start() must be called before "
                    "generate_eval_completion()."
                )
            )
        if int(max_tokens) <= 0:
            return [], "", False
        payload: dict[str, Any] = {
            "prompt": [int(t) for t in prompt_token_ids],
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "samplers": ["temperature"],
            "repeat_penalty": 1.0,
            "return_tokens": True,
            "cache_prompt": False,
        }
        if seed is not None:
            payload["seed"] = int(seed) & 0x7FFFFFFF
        if stop:
            payload["stop"] = [str(s) for s in stop]
        body = llama_server_post_json(
            self.base_url, "/completion", payload, timeout_s=self.request_timeout_s
        )
        raw_tokens = body.get("tokens")
        if not isinstance(raw_tokens, list):
            raise RuntimeError("GGUF server /completion eval response omitted 'tokens'.")
        token_ids: list[int] = []
        for idx, tid in enumerate(raw_tokens):
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise RuntimeError(
                    f"GGUF server eval returned non-integer token ID at index {idx}: {tid!r}."
                )
            token_ids.append(int(tid))
        text = str(body.get("content") or "")
        if not text and token_ids and self.tokenizer is not None:
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return token_ids, text, str(body.get("stop_type") or "").strip().lower() in ("eos", "word")

    def generate_batch(
        self, requests: Sequence[SequentialRolloutRequest]
    ) -> list[SequentialRolloutResult]:
        if not requests:
            return []
        results: list[SequentialRolloutResult] = []
        total_n = 0
        total_ms = 0.0
        for req in requests:
            generations = []
            for gen_idx in range(int(req.num_generations)):
                gen, pred_n, pred_ms = self._generate_one_completion(req, gen_idx=gen_idx)
                generations.append(gen)
                total_n = total_n + pred_n
                total_ms = total_ms + pred_ms
            results.append(
                SequentialRolloutResult(
                    prompt_index=req.prompt_index,
                    prompt_token_ids=list(req.prompt_token_ids),
                    generations=generations,
                    raw_prompt=req.raw_prompt,
                    row=dict(req.row),
                )
            )
        self.last_round_stats.update(
            {
                "predicted_tokens": int(total_n),
                "predicted_ms": round(total_ms, 2),
                "decode_tok_s": round(total_n / (total_ms / 1000.0), 3)
                if (total_n > 0 and total_ms > 0.0)
                else None,
            }
        )
        return results

    def stop(
        self,
        *,
        grace_s: float = 25.0,
        verify_vram: bool = True,
        allowed_pids: Collection[int] | None = None,
        vram_tolerance_gib: float = 1.5,
    ) -> dict[str, Any]:
        self._port = None
        transient = self._transient_lora_gguf
        self._transient_lora_gguf = None
        if transient is not None:
            with contextlib.suppress(OSError):
                transient.unlink()
        return _stop_managed_process(
            self,
            stop_llama_server,
            grace_s=grace_s,
            verify_vram=verify_vram,
            allowed_pids=allowed_pids,
            vram_tolerance_gib=vram_tolerance_gib,
        )


@dataclass
class SequentialJudgeResult:
    """Scores and telemetry produced by :class:`SequentialJudgeRunner`."""

    judge_model: str
    scores: list[list[float | None]]
    graded_count: int
    parse_failures: int
    mean_score: float | None
    vram_after_stop: dict[str, Any]


def _parse_judge_score(text: str) -> float | None:
    """Parse a judge score on ONE unified 0-10 scale and normalize to ``[0.0, 1.0]``."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    score_matches = _SCORE_RE.findall(cleaned)
    if score_matches:
        val = float(score_matches[-1])
        return (val / 10.0) if (math.isfinite(val) and 0.0 <= val <= 10.0) else None
    verdict_matches = _VERDICT_RE.findall(cleaned)
    if verdict_matches:
        return 1.0 if verdict_matches[-1].upper() in ("CORRECT", "YES", "PASS") else 0.0
    non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if non_empty:
        m_bare = _BARE_SCORE_LINE_RE.match(non_empty[-1])
        if m_bare:
            val = float(m_bare.group(1))
            return (val / 10.0) if (math.isfinite(val) and 0.0 <= val <= 10.0) else None
    return None


class SequentialJudgeRunner:
    """Serves a non-same-family judge model sequentially on the same GPU and verifies teardown."""

    def __init__(
        self,
        *,
        judge_model: str,
        policy_model: str,
        work_dir: Path,
        judge_model_id: str | None = None,
        policy_model_id: str | None = None,
        revision: str | None = None,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        gpu_memory_utilization: float = 0.80,
        vram_limit_gb: float | None = None,
        max_model_len: int = 4096,
        max_tokens: int = 256,
        reasoning_effort: str | None = None,
        cudagraph_mode: str = "PIECEWISE",
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
        concurrency: int = 8,
        timeout_s: float = 120.0,
    ) -> None:
        from actuator.eval.providers import validate_judge_against_policy

        j_cands = tuple(
            dict.fromkeys(
                s for s in (str(judge_model_id or "").strip(), str(judge_model or "").strip()) if s
            )
        )
        p_cands = tuple(
            dict.fromkeys(
                s
                for s in (str(policy_model_id or "").strip(), str(policy_model or "").strip())
                if s
            )
        )
        for j_cand in j_cands:
            for p_cand in p_cands:
                validate_judge_against_policy(
                    j_cand,
                    p_cand,
                    allow_smaller_judge=True,
                    context="training.sequential_judge_model",
                )
        self.judge_model = str(judge_model)
        self.judge_model_id = str(judge_model_id or judge_model)
        self.policy_model = str(policy_model)
        self.policy_model_id = str(policy_model_id or policy_model)
        self.revision = str(revision).strip() if revision else None
        self.work_dir = Path(work_dir)
        self.gpu_index = int(gpu_index)
        self.gpu_uuid = gpu_uuid
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.vram_limit_gb = vram_limit_gb
        self.max_model_len = _judge_max_model_len(self.judge_model, max_model_len)
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self.cudagraph_mode = str(cudagraph_mode or "PIECEWISE").strip().upper()
        self.enforce_eager = bool(enforce_eager)
        self.trust_remote_code = bool(trust_remote_code)
        self.concurrency = max(1, int(concurrency))
        self.timeout_s = float(timeout_s)
        self._last_teardown_verified = False

    def _grade_single(
        self,
        base_url: str,
        served_model: str,
        *,
        prompt_text: str,
        completion_text: str,
        reference: str | None,
    ) -> float | None:
        if reference is not None:
            user_content = (
                "Grade whether the candidate response correctly answers the user prompt relative to "
                "the reference answer on a 0 to 10 scale (0 = completely wrong, 10 = completely correct).\n\n"
                f"Prompt:\n{prompt_text[:1200]}\n\nReference Answer:\n{reference[:600]}\n\n"
                f"Candidate Response:\n{completion_text[:1200]}\n\nRespond with final lines in the exact format:\n"
                "VERDICT: CORRECT\nSCORE: <number between 0 and 10>\nor\nVERDICT: INCORRECT\nSCORE: <number between 0 and 10>"
            )
        else:
            user_content = (
                "Rate the quality and correctness of the candidate response to the prompt on a 0 to 10 scale "
                "(0 = completely wrong, 10 = completely correct).\n\n"
                f"Prompt:\n{prompt_text[:1200]}\n\nCandidate Response:\n{completion_text[:1200]}\n\n"
                "Respond with a final line in the exact format:\nSCORE: <number between 0 and 10>"
            )
        payload: dict[str, Any] = {
            "model": served_model,
            "messages": [
                {"role": "system", "content": "You are a concise, impartial grading judge."},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        body = loopback_post_json(
            f"{base_url}/v1/chat/completions", payload, timeout=self.timeout_s
        )
        choices = body.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        return _parse_judge_score(
            str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        )

    def grade_round(
        self,
        rollouts: Sequence[SequentialRolloutResult],
        *,
        round_idx: int,
        baseline_used_gib: float | None = None,
    ) -> SequentialJudgeResult:
        self._last_teardown_verified = False
        server = ManagedLocalVLLMServer(
            model=self.judge_model,
            revision=self.revision,
            served_model_name="actuator_seq_judge",
            gpu_index=self.gpu_index,
            gpu_uuid=self.gpu_uuid,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            vram_limit_gb=self.vram_limit_gb,
            max_num_seqs=max(4, self.concurrency),
            enable_lora=False,
            cudagraph_mode=self.cudagraph_mode,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
            logprobs_mode=None,
            log_path=self.work_dir / f"round_{round_idx:04d}_judge_vllm.log",
        )
        tasks = [
            (
                g_idx,
                s_idx,
                res.raw_prompt
                if isinstance(res.raw_prompt, str)
                else "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}"
                    for m in (res.raw_prompt or ())
                    if isinstance(m, Mapping)
                ),
                gen.text,
                _extract_reference_answer(res.row),
            )
            for g_idx, res in enumerate(rollouts)
            for s_idx, gen in enumerate(res.generations)
        ]
        scores: list[list[float | None]] = [[None] * len(res.generations) for res in rollouts]
        graded = failures = 0
        vram_after_stop: dict[str, Any] = {}
        try:
            served_model = server.start(baseline_used_gib=baseline_used_gib)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self.concurrency, max(1, len(tasks)))
            ) as pool:
                fut_map = {
                    pool.submit(
                        self._grade_single,
                        server.base_url,
                        served_model,
                        prompt_text=p_txt,
                        completion_text=c_txt,
                        reference=ref,
                    ): (g_idx, s_idx)
                    for g_idx, s_idx, p_txt, c_txt, ref in tasks
                }
                for fut, (g_idx, s_idx) in fut_map.items():
                    val = fut.result()
                    scores[g_idx][s_idx] = val
                    graded += int(val is not None)
                    failures += int(val is None)
        finally:
            vram_after_stop = server.stop(verify_vram=True)
            self._last_teardown_verified = _teardown_is_verified_clear(vram_after_stop)
        if not self._last_teardown_verified:
            raise RuntimeError(
                f"Sequential judge teardown did not verify clean GPU release: {vram_after_stop!r}."
            )
        valid_vals = [v for row in scores for v in row if v is not None]
        return SequentialJudgeResult(
            judge_model=self.judge_model_id,
            scores=scores,
            graded_count=graded,
            parse_failures=failures,
            mean_score=(sum(valid_vals) / len(valid_vals)) if valid_vals else None,
            vram_after_stop=vram_after_stop,
        )


@dataclass
class SequentialGRPOConfig:
    """Configuration for :class:`SequentialGRPOTrainer`."""

    base_model: str
    base_revision: str | None = None
    policy_model_id: str = ""
    stop_after_round: int | None = None
    sequential_judge_model: str | None = None
    sequential_judge_model_id: str | None = None
    sequential_judge_revision: str | None = None
    sequential_judge_reasoning_effort: str | None = None
    sequential_judge_max_tokens: int = 256
    vllm_gpu_memory_utilization: float = 0.85
    vllm_max_model_len: int | None = None
    max_length: int | None = None
    vllm_max_num_seqs: int = 16
    cudagraph_mode: str = "PIECEWISE"
    enforce_eager: bool = False
    lora_r: int | None = None
    trust_remote_code: bool = False
    enable_thinking: bool | None = None
    vram_limit_gb: float | None = None
    loss_type: str = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    ipo_eps: float = 0.2
    max_importance_ratio: float = 10.0
    seq_veto_threshold: float | None = 1e-4
    microbatch_tokens: int | None = None
    rollout_concurrency: int = 8
    health_timeout_s: float = 600.0
    rollout_backend_kind: str = "vllm"


def get_sequential_grpo_trainer_class() -> type[Any]:
    """Build and cache ``SequentialGRPOTrainer(GRPOTrainer)`` lazily (zero top-level torch)."""
    global _SEQUENTIAL_TRAINER_CLS_CACHE
    if _SEQUENTIAL_TRAINER_CLS_CACHE is not None:
        return _SEQUENTIAL_TRAINER_CLS_CACHE

    from trl import GRPOTrainer

    from actuator.errors import ActuatorRefusal

    class SequentialGRPOTrainer(GRPOTrainer):
        """1-GPU stop-and-swap GRPO trainer with pluggable rollout backend and sequential judge."""

        actuator_vllm_mode: str | None = "sequential"

        def __init__(
            self,
            *args: Any,
            sequential_config: SequentialGRPOConfig,
            rollout_backend: RolloutBackend | None = None,
            pause_hook: PauseHook | None = None,
            resume_hook: ResumeHook | None = None,
            judge_runner: SequentialJudgeRunner | None = None,
            **kwargs: Any,
        ) -> None:
            grpo_args = kwargs.get("args")
            if kwargs.get("environment_factory") is not None or kwargs.get("tools"):
                raise ActuatorRefusal(
                    "SequentialGRPOTrainer does not support multi-turn environment_factory or tool-calling rollouts; "
                    "use training.vllm_mode: async or colocate.",
                    code="compat_conflict",
                )
            if grpo_args is not None:
                if getattr(grpo_args, "load_best_model_at_end", False):
                    raise ActuatorRefusal(
                        (
                            "SequentialGRPOTrainer does not support load_best_model_at_end / "
                            "select_best / early_stop."
                        ),
                        code="compat_conflict",
                    )
                if getattr(grpo_args, "use_adaptive_entropy", False):
                    raise ActuatorRefusal(
                        (
                            "SequentialGRPOTrainer does not support adaptive entropy "
                            "(use_adaptive_entropy)."
                        ),
                        code="compat_conflict",
                    )
                if getattr(grpo_args, "use_vllm", False):
                    grpo_args.use_vllm = False

            self.sequential_config = sequential_config
            is_vllm = (
                str(sequential_config.rollout_backend_kind or "vllm").strip().lower() == "vllm"
            )
            self.actuator_vllm_mode = "sequential" if is_vllm else None
            self._custom_rollout_backend = rollout_backend
            self._pause_hook = pause_hook
            self._resume_hook = resume_hook
            self._custom_judge_runner = judge_runner
            self._tokens_seen = 0
            self.actuator_sequential: dict[str, Any] = {
                "vllm_mode": "sequential" if is_vllm else None,
                "rollout_backend": str(sequential_config.rollout_backend_kind or "vllm"),
                "cudagraph_mode": (
                    (
                        "EAGER"
                        if sequential_config.enforce_eager
                        else sequential_config.cudagraph_mode
                    )
                    if is_vllm
                    else None
                ),
                "completed_rounds": 0,
                "global_step": 0,
                "stopped_after_round": None,
                "judge_model": sequential_config.sequential_judge_model_id
                or sequential_config.sequential_judge_model,
                "rounds": [],
            }
            super().__init__(*args, **kwargs)
            from actuator.recipes.schema import _TRL_GRPO_LOSSES

            if str(getattr(self, "loss_type", "dapo")).strip().lower() not in _TRL_GRPO_LOSSES:
                self.loss_type = "dapo"
            if (
                float(getattr(self, "entropy_coef", getattr(self.args, "entropy_coef", 0.0)) or 0.0)
                > 0.0
            ):
                self._entropy_bonus_enabled = True

        def compute_loss(
            self,
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if (
                isinstance(inputs, Mapping)
                and inputs.get("_actuator_sequential_microbatch") is True
            ):
                return _compute_sequential_mb_loss(
                    self, model, inputs, return_outputs=return_outputs
                )
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        def _export_policy_for_rollout(
            self, round_dir: Path, *, round_idx: int
        ) -> tuple[Path | None, bool]:
            return _export_policy_for_rollout(self, round_dir, round_idx=round_idx)

        def _save_round_checkpoint(self, **kwargs: Any) -> Path:
            return _save_round_checkpoint(self, **kwargs)

        def _restore_from_checkpoint(self, checkpoint_path: str | Path, **kwargs: Any) -> Any:
            return _restore_from_checkpoint(self, checkpoint_path, **kwargs)

        def _build_off_policy_loss_config(self) -> Any:
            return _build_off_policy_loss_config(self)

        def _score_rollouts(
            self, rollouts: Sequence[SequentialRolloutResult], **kwargs: Any
        ) -> Any:
            return _score_rollouts(self, rollouts, **kwargs)

        def _run_off_policy_update(self, trajectories: Sequence[Any], **kwargs: Any) -> Any:
            return _run_off_policy_update(self, trajectories, **kwargs)

        def train(
            self,
            resume_from_checkpoint: str | bool | None = None,
            trial: Any = None,
            ignore_keys_for_eval: list[str] | None = None,
            **kwargs: Any,
        ) -> Any:
            handle = _get_layer_stream_handle(self.model)
            prev_refuse = (
                handle.set_refuse_generate(True)
                if (handle is not None and callable(getattr(handle, "set_refuse_generate", None)))
                else None
            )
            try:
                return _run_sequential_train_impl(
                    self,
                    resume_from_checkpoint=resume_from_checkpoint,
                    vllm_backend_cls=ManagedVLLMRolloutBackend,
                    judge_runner_cls=SequentialJudgeRunner,
                )
            finally:
                if (
                    prev_refuse is not None
                    and handle is not None
                    and callable(getattr(handle, "set_refuse_generate", None))
                ):
                    handle.set_refuse_generate(prev_refuse)

    _SEQUENTIAL_TRAINER_CLS_CACHE = SequentialGRPOTrainer
    return SequentialGRPOTrainer


def __getattr__(name: str) -> Any:
    if name == "SequentialGRPOTrainer":
        return get_sequential_grpo_trainer_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
