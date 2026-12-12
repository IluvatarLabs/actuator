"""Main Evolution Strategies (ES) trainer and Actuator recipe bridge.

Implements the outer ES optimization loop (arXiv:2509.24372 + Actuator precision/variance fixes)
over both single-turn reward functions (TRL / Actuator probe packs / verifiers / LLM judges /
simple ``(response, target) -> float`` callables) and multi-turn :class:`RolloutEnvironment`
tool-calling episodes using Common Random Numbers (CRN) across all ``N`` perturbations.

Lifecycle features:
- Zero-variance step skip guard (``std(rewards) < 1e-8`` -> skip update, log ``zero_var_skipped``).
- Live telemetry written to both ``<run_dir>/metrics.jsonl`` (Actuator 12-key frozen contract
  plus ES metrics) and ``<run_dir>/progress.json`` (atomic snapshot for Studio).
- Graceful Stop-and-Keep via ``<run_dir>/stop`` file and clean SIGINT/SIGTERM handling.
- Rolling checkpoints under ``<run_dir>/checkpoints/checkpoint-<step>/`` with ``es_state.json``,
  rotation to ``save_total_limit``, and exact deterministic resume via ``resume_from_checkpoint``.
- Atomic final model export to ``output_dir``.

Zero third-party ML imports at module top-level.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib.util
import inspect
import json
import logging
import math
import multiprocessing
import os
import pickle
import queue
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.adapters._time_left import TimeLeft
from actuator.adapters.es.perturbation import (
    MASTER_WEIGHT_MODES,
    NOISE_MODES,
    REWARD_SHAPING_MODES,
    sample_iteration_tasks,
    shape_rewards,
    splitmix64,
)
from actuator.adapters.es.workers import (
    ROLLOUT_BACKENDS,
    ESWorkerPool,
    WorkerConfig,
    resolve_rollout_backend,
)
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "ESRunConfig",
    "ESRunResult",
    "resolve_rollout_backend",
    "run_es_recipe",
    "train_es",
]

_STOP_FILE = "stop"
_METRICS_FILE = "metrics.jsonl"
_PROGRESS_FILE = "progress.json"
_STATE_FILE = "es_state.json"
_MASTER_WEIGHT_PREFIX = "es_master_weights"

_FATAL_REWARD_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ActuatorRefusal,
    ImportError,
    FileNotFoundError,
    PermissionError,
    SyntaxError,
    NameError,
    AttributeError,
    TypeError,
    KeyError,
    ValueError,
    IndexError,
    ZeroDivisionError,
    AssertionError,
    NotImplementedError,
    MemoryError,
    KeyboardInterrupt,
    SystemExit,
)

_FRAMED_PROMPT_MARKERS: tuple[str, ...] = (
    "<|im_start|>",
    "<|start_header_id|>",
    "<start_of_turn>",
    "[INST]",
    "<|begin_of_text|>",
    "<|user|>",
)


@dataclass
class ESRunConfig:
    """Configuration for an Evolution Strategies training run."""

    model: str
    output_dir: str | Path = "output"
    run_dir: str | Path | None = None
    tokenizer: str | None = None

    # Parameter space & quantization
    param_space: Literal["full", "lora"] = "full"
    quantization: Literal["nf4"] | None = None
    dtype: str = "bfloat16"
    device: str | None = None
    trust_remote_code: bool = False
    chat_template: str | None = None
    enable_thinking: bool | None = False

    # ES algorithm hyperparameters
    steps: int = 100
    population_size: int = 30
    sigma: float = 1e-3
    alpha: float = 5e-4
    antithetic: bool = True
    noise_mode: Literal["iid", "layer_shared"] = "iid"
    master_weights: Literal["fp32_cpu", "bf16_cpu_sr", "native_inplace"] = "fp32_cpu"
    reward_shaping: Literal["z_score", "centered_rank"] = "z_score"
    seed: int = 42

    # Rollout batching & decoding
    batch_size: int = 8
    mini_batch_size: int | None = None
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    n_samples: int = 1
    stop: tuple[str, ...] = ()
    eval_batch_size: int = 16
    max_turns: int = 6

    # LoRA settings (when param_space == "lora")
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: str | tuple[str, ...] = "all-linear"

    # Rollout worker / backend settings
    rollout_backend: Literal["auto", "vllm", "torch", "mlx"] = "auto"
    num_workers: int = 1
    tp_size: int = 1
    gpu_memory_utilization: float = 0.75
    max_model_len: int | None = None
    enforce_eager: bool = False

    # Rewards, evaluation, checkpoints, lifecycle
    reward_timeout_s: float = 30.0
    eval_every: int = 0
    save_steps: int = 0
    save_total_limit: int = 2
    resume_from_checkpoint: str | Path | None = None
    checksum_every: int = 10
    select_best: bool = False

    def validate(self) -> None:
        if not self.model or not str(self.model).strip():
            raise ValueError("ESRunConfig.model must be a non-empty model id or path")
        if self.param_space not in ("full", "lora"):
            raise ValueError(f"param_space must be 'full' or 'lora', got {self.param_space!r}")
        if self.quantization is not None and self.quantization != "nf4":
            raise ValueError(f"quantization must be None or 'nf4', got {self.quantization!r}")
        if self.quantization == "nf4" and self.param_space != "lora":
            raise ValueError("quantization='nf4' requires param_space='lora'")
        if self.device is not None and self.device not in ("cpu", "mps", "cuda"):
            raise ValueError(f"device must be None, 'cpu', 'mps', or 'cuda', got {self.device!r}")
        if self.steps <= 0:
            raise ValueError(f"steps must be > 0, got {self.steps}")
        if self.population_size < 2:
            raise ValueError(f"population_size must be >= 2, got {self.population_size}")
        if self.antithetic and self.population_size % 2 != 0:
            raise ValueError(
                f"antithetic=True requires an even population_size, got {self.population_size}"
            )
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError(f"sigma must be finite and > 0, got {self.sigma}")
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}")
        if self.noise_mode not in NOISE_MODES:
            raise ValueError(f"noise_mode must be one of {NOISE_MODES}, got {self.noise_mode!r}")
        if self.master_weights not in MASTER_WEIGHT_MODES:
            raise ValueError(
                f"master_weights must be one of {MASTER_WEIGHT_MODES}, got {self.master_weights!r}"
            )
        if self.reward_shaping not in REWARD_SHAPING_MODES:
            raise ValueError(
                f"reward_shaping must be one of {REWARD_SHAPING_MODES}, "
                f"got {self.reward_shaping!r}"
            )
        if self.rollout_backend not in ROLLOUT_BACKENDS:
            raise ValueError(
                f"rollout_backend must be one of {ROLLOUT_BACKENDS}, got {self.rollout_backend!r}"
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.mini_batch_size is not None and self.mini_batch_size <= 0:
            raise ValueError(f"mini_batch_size must be > 0, got {self.mini_batch_size}")
        if self.n_samples <= 0:
            raise ValueError(f"n_samples must be >= 1, got {self.n_samples}")
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if self.num_workers <= 0 or self.tp_size <= 0:
            raise ValueError("num_workers and tp_size must be >= 1")
        if self.reward_timeout_s <= 0.0:
            raise ValueError(f"reward_timeout_s must be > 0, got {self.reward_timeout_s}")
        if self.save_total_limit <= 0:
            raise ValueError(f"save_total_limit must be > 0, got {self.save_total_limit}")


@dataclass
class ESRunResult:
    """Outcome summary returned by :func:`train_es` and :func:`run_es_recipe`."""

    output_dir: Path
    artifact_kind: Literal["hf_model", "peft_adapter"]
    steps_completed: int
    stopped_early: bool
    rollout_backend: str
    param_space: str
    master_weights: str
    final_reward_mean: float | None
    best_reward_mean: float | None
    zero_variance_steps: int
    total_rollouts: int
    peak_vram_gib: float | None
    elapsed_seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)
    training_summary: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    best_step: int | None = None
    initial_eval_reward: float | None = None
    final_eval_reward: float | None = None
    reward_timeouts: int = 0
    metrics_path: Path | None = None
    progress_path: Path | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def backend(self) -> str:
        return self.rollout_backend

    @property
    def elapsed_s(self) -> float:
        return self.elapsed_seconds


# ---------------------------------------------------------------------------
# Prompt formatting & reward execution helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _is_already_framed(text: str) -> bool:
    return any(marker in text for marker in _FRAMED_PROMPT_MARKERS)


def _apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools_schema: list[Any] | None = None,
    enable_thinking: bool | None = None,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if tools_schema:
        kwargs["tools"] = tools_schema
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("tools", None)
        try:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
    return str(rendered)


def _format_messages_or_prompt(
    tokenizer: Any,
    raw_prompt: Any,
    *,
    system_prompt: str | None = None,
    tools_schema: list[Any] | None = None,
    enable_thinking: bool | None = None,
) -> str:
    """Render a raw prompt (message list or text) into a model-ready string."""
    has_template = bool(
        tokenizer is not None
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    )

    if isinstance(raw_prompt, Sequence) and not isinstance(raw_prompt, (str, bytes)):
        messages = [dict(m) for m in raw_prompt if isinstance(m, Mapping)]
        if system_prompt and (not messages or messages[0].get("role") != "system"):
            messages.insert(0, {"role": "system", "content": system_prompt})
        if has_template:
            return _apply_chat_template_safe(
                tokenizer,
                messages,
                tools_schema=tools_schema,
                enable_thinking=enable_thinking,
            )
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)

    text = str(raw_prompt)
    if _is_already_framed(text):
        return text
    if has_template:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        return _apply_chat_template_safe(
            tokenizer,
            messages,
            tools_schema=tools_schema,
            enable_thinking=enable_thinking,
        )
    if system_prompt:
        return f"{system_prompt}\n\n{text}"
    return text


def _row_prompt(row: Mapping[str, Any]) -> Any:
    for key in ("prompt", "messages", "question", "input", "instruction", "text"):
        if key in row and row[key] is not None:
            return row[key]
    raise KeyError(
        f"ES training row has no prompt column (expected one of prompt/messages/question/input); "
        f"found keys: {sorted(row)}"
    )


def _is_trl_reward_callable(fn: Callable[..., Any]) -> bool:
    """Detect whether ``fn`` follows TRL's ``fn(completions=..., prompts=..., **cols)`` contract."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    if "completions" in sig.parameters:
        return True
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    return has_var_kw and params[0].name in ("completions", "responses", "outputs")


def _extract_row_target(row: Mapping[str, Any]) -> Any:
    for key in ("answer", "solution", "target", "expected", "label", "check", "ground_truth"):
        if key in row and row[key] is not None:
            return row[key]
    return row


def _coerce_reward_score(raw: Any) -> float:
    """Convert a reward output to float, preserving ``NaN`` for None/non-finite (never 0.0)."""
    if raw is None:
        return math.nan
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(
            f"Reward function returned non-numeric score {raw!r} ({type(raw).__name__})"
        )
    val = float(raw)
    return val if math.isfinite(val) else math.nan


def _completion_to_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if (
        isinstance(item, Sequence)
        and not isinstance(item, (str, bytes))
        and item
        and isinstance(item[-1], Mapping)
    ):
        return str(item[-1].get("content", ""))
    return str(item)


def _call_reward_once(
    reward_fn: Callable[..., Any],
    completions: Sequence[str],
    batch_rows: Sequence[Mapping[str, Any]],
) -> list[float]:
    """Invoke ``reward_fn`` (either TRL batch style or per-item ``(response, target)`` style).

    Preserves ``math.nan`` for ``None`` / non-finite scores so callers can exclude failed
    candidates instead of silently masking them as ``0.0``.
    """
    n = len(completions)
    if n == 0:
        return []

    if _is_trl_reward_callable(reward_fn):
        raw_prompts = [_row_prompt(r) for r in batch_rows]
        is_conversational = any(
            isinstance(p, Sequence) and not isinstance(p, (str, bytes)) for p in raw_prompts
        )
        formatted_completions: list[Any] = (
            [[{"role": "assistant", "content": text}] for text in completions]
            if is_conversational
            else list(completions)
        )
        # Gather extra dataset columns as parallel lists matching TRL's GRPO contract.
        all_keys: set[str] = set()
        for row in batch_rows:
            all_keys.update(row.keys())
        extra_cols: dict[str, list[Any]] = {}
        for key in all_keys:
            if key in ("prompt", "completions", "prompts"):
                continue
            extra_cols[key] = [row.get(key) for row in batch_rows]

        sig = inspect.signature(reward_fn)
        params_list = list(sig.parameters.values())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params_list)
        comp_param = sig.parameters.get("completions")
        use_kw = (
            comp_param is not None and comp_param.kind != inspect.Parameter.POSITIONAL_ONLY
        ) or has_var_kw

        if use_kw:
            call_kwargs: dict[str, Any] = {}
            if has_var_kw or "prompts" in sig.parameters:
                call_kwargs["prompts"] = raw_prompts
            for key, col_vals in extra_cols.items():
                if has_var_kw or key in sig.parameters:
                    call_kwargs[key] = col_vals
            scores = reward_fn(completions=formatted_completions, **call_kwargs)
        else:
            scores = reward_fn(formatted_completions, raw_prompts)

        if inspect.isawaitable(scores):
            scores = asyncio.run(scores)
        out = [_coerce_reward_score(s) for s in scores]
        if len(out) != n:
            raise ValueError(
                f"TRL reward function returned {len(out)} scores for {n} completions"
            )
        return out

    # Simple per-example callable: (response, target) -> float OR (response,) -> float
    try:
        sig = inspect.signature(reward_fn)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        takes_one = len(positional) == 1 and not any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        takes_one = False

    out = []
    for text, row in zip(completions, batch_rows, strict=True):
        raw_score = reward_fn(text) if takes_one else reward_fn(text, _extract_row_target(row))
        if inspect.isawaitable(raw_score):
            raw_score = asyncio.run(raw_score)
        out.append(_coerce_reward_score(raw_score))
    return out


def _reward_spec_is_subproc_safe(reward_spec: str | None) -> bool:
    """Return ``True`` if ``reward_spec`` can be initialized inside the killable reward worker.

    Every string reward spec (``FILE.py:fn``, weighted ``FILE.py:fn=2,trl:accuracy_reward``,
    ``env:*``, ``verifier:*``, ``trl:*``, ``judge:*``, probe packs) is safe EXCEPT live GPU
    reward models (``rm:*``), which should stay in-process to avoid duplicating GPU allocations.
    """
    if not isinstance(reward_spec, str) or not reward_spec.strip():
        return False
    try:
        from actuator.probes.reward import _entries

        entries = [entry for entry, _w in _entries(reward_spec)]
    except Exception:  # noqa: BLE001
        entries = [part.strip() for part in reward_spec.split(",") if part.strip()]
    if not entries:
        return False
    return not any(entry.startswith("rm:") for entry in entries)


def _module_is_fresh_importable(mod_name: str | None) -> bool:
    """Return ``True`` only if ``mod_name`` can be imported in a fresh spawned interpreter.

    Rejects synthetic ``spec_from_file_location`` modules injected into ``sys.modules``
    (including ``actuator_reward_*`` / ``_actuator_reward*``), interactive/anonymous ``<*>``
    modules, and ``__main__``. Walks ``sys.meta_path`` directly so entries that only exist in
    the parent's ``sys.modules`` cache do not fool ``importlib.util.find_spec``.
    """
    if not isinstance(mod_name, str) or not mod_name:
        return False
    if mod_name == "__main__" or mod_name.startswith(
        ("<", "actuator_reward_", "_actuator_reward")
    ):
        return False
    if mod_name == "builtins" or mod_name in sys.builtin_module_names:
        return True
    try:
        if importlib.util.find_spec(mod_name) is None:
            return False
    except (ImportError, ValueError, AttributeError):
        return False

    search_path: Any = None
    prefix = ""
    for part in mod_name.split("."):
        prefix = f"{prefix}.{part}" if prefix else part
        found_spec = None
        for finder in sys.meta_path:
            find_spec_fn = getattr(finder, "find_spec", None)
            if find_spec_fn is None:
                continue
            try:
                found_spec = find_spec_fn(prefix, search_path)
            except Exception:  # noqa: BLE001
                found_spec = None
            if found_spec is not None:
                break
        if found_spec is None:
            return False
        search_path = found_spec.submodule_search_locations
    return True


def _is_picklable(obj: Any) -> bool:
    try:
        pickle.dumps(obj)
        return True
    except Exception:  # noqa: BLE001
        return False


def _is_spawn_picklable_callable(fn: Any) -> bool:
    """Check both ``pickle.dumps`` AND fresh-interpreter module importability for ``fn``."""
    if not _is_picklable(fn):
        return False
    if isinstance(fn, functools.partial):
        return _is_spawn_picklable_callable(fn.func)
    if inspect.ismethod(fn):
        return _module_is_fresh_importable(
            getattr(fn.__func__, "__module__", None)
        ) and _module_is_fresh_importable(getattr(type(fn.__self__), "__module__", None))
    mod_name = getattr(fn, "__module__", None) or getattr(type(fn), "__module__", None)
    return _module_is_fresh_importable(mod_name)


def _reward_subprocess_main(req_q: Any, resp_q: Any) -> None:
    """Reusable daemon subprocess worker for timeout-killable reward evaluation."""
    spec_cache: dict[str, Callable[..., Any]] = {}
    resp_q.put(("ready",))
    try:
        while True:
            item = req_q.get()
            if item is None:
                break
            mode = item[0]
            try:
                if mode == "spec":
                    _, spec_str, completions, batch_rows = item
                    fn = spec_cache.get(spec_str)
                    if fn is None:
                        from actuator.probes.reward import reward_functions

                        funcs, weights = reward_functions(spec_str, batch_rows, training=True)
                        fn = _combine_weighted_rewards(funcs, weights)
                        spec_cache[spec_str] = fn
                    scores = _call_reward_once(fn, completions, batch_rows)
                else:
                    _, reward_fn, completions, batch_rows = item
                    scores = _call_reward_once(reward_fn, completions, batch_rows)
                resp_q.put(("ok", scores))
            except BaseException as exc:  # noqa: BLE001
                is_fatal = isinstance(exc, _FATAL_REWARD_EXCEPTIONS)
                try:
                    pickle.dumps(exc)
                    resp_q.put(("exc", exc))
                except Exception:  # noqa: BLE001
                    resp_q.put(("exc_info", type(exc).__name__, str(exc), is_fatal))
    finally:
        with contextlib.suppress(Exception):
            req_q.cancel_join_thread()
        with contextlib.suppress(Exception):
            req_q.close()


class _TimeoutScorer:
    """Timeout-enforcing reward & environment scorer without leaked ThreadPoolExecutor threads.

    - String reward specs (``FILE.py:fn``, weighted combinations, ``env:*``, ``verifier:*``,
      ``trl:*``, ``judge:*``, packs — everything except live GPU ``rm:*``) and genuinely
      fresh-importable pickleable callables execute in a reusable spawned daemon subprocess
      that is terminated/killed immediately on timeout (zero leaked threads, zero exit hangs).
    - Non-pickleable callables (closures, lambdas, ``rm:*``, stateful ``RolloutEnvironment``
      calls) run inside a plain daemon ``threading.Thread`` (never ``ThreadPoolExecutor``,
      whose atexit handler blocks interpreter exit).
    - ``ActuatorRefusal`` and programming/configuration exceptions propagate immediately and
      are NEVER masked as ``0.0``.
    """

    def __init__(self, timeout_s: float, *, reward_spec: str | None = None) -> None:
        self.timeout_s = float(timeout_s)
        self.reward_spec: str | None = (
            reward_spec if _reward_spec_is_subproc_safe(reward_spec) else None
        )
        self.timeouts = 0
        self.last_used_subprocess = False
        self._proc: Any = None
        self._req_q: Any = None
        self._resp_q: Any = None
        self._subproc_unavailable = False

    def _ensure_subproc(self) -> bool:
        if self._subproc_unavailable:
            return False
        if self._proc is not None and self._proc.is_alive():
            return True
        self._kill_subproc()
        ctx = multiprocessing.get_context("spawn")
        req_q = ctx.Queue()
        resp_q = ctx.Queue()
        proc = ctx.Process(
            target=_reward_subprocess_main,
            args=(req_q, resp_q),
            name="actuator-es-reward-worker",
            daemon=True,
        )
        try:
            proc.start()
        except Exception as exc:  # noqa: BLE001
            for q in (req_q, resp_q):
                with contextlib.suppress(Exception):
                    q.cancel_join_thread()
                with contextlib.suppress(Exception):
                    q.close()
            logger.debug("Reward subprocess spawn unavailable (%s); using daemon thread", exc)
            self._subproc_unavailable = True
            return False

        # Wait briefly for worker ready handshake; detect missing __main__ guard / boot crash fast.
        deadline = time.monotonic() + min(10.0, max(2.0, self.timeout_s))
        while time.monotonic() < deadline:
            try:
                msg = resp_q.get(timeout=0.05)
                if msg == ("ready",):
                    self._proc = proc
                    self._req_q = req_q
                    self._resp_q = resp_q
                    return True
                break
            except queue.Empty:
                if not proc.is_alive():
                    break

        for q in (req_q, resp_q):
            with contextlib.suppress(Exception):
                q.cancel_join_thread()
            with contextlib.suppress(Exception):
                q.close()
        with contextlib.suppress(Exception):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
        logger.debug(
            "Reward subprocess failed bootstrap (exitcode=%s); falling back to daemon thread",
            proc.exitcode,
        )
        self._subproc_unavailable = True
        return False

    def _kill_subproc(self) -> None:
        proc = self._proc
        req_q = self._req_q
        resp_q = self._resp_q
        self._proc = None
        self._req_q = None
        self._resp_q = None
        for q in (req_q, resp_q):
            if q is not None:
                with contextlib.suppress(Exception):
                    q.cancel_join_thread()
                with contextlib.suppress(Exception):
                    q.close()
        if proc is not None:
            with contextlib.suppress(Exception):
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
                else:
                    proc.join(timeout=0.5)

    def _run_in_daemon_thread(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_timeout_finish: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> tuple[Any, bool, str | None, bool]:
        result_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        abandoned = threading.Event()

        def _target() -> None:
            try:
                val = fn(*args, **kwargs)
                if abandoned.is_set():
                    if on_timeout_finish is not None:
                        with contextlib.suppress(Exception):
                            on_timeout_finish(val)
                    return
                result_q.put(("ok", val))
            except BaseException as exc:  # noqa: BLE001
                if abandoned.is_set():
                    if on_timeout_finish is not None:
                        with contextlib.suppress(Exception):
                            on_timeout_finish(None)
                    return
                result_q.put(("exc", exc))

        thread = threading.Thread(target=_target, name="es-reward-call", daemon=True)
        thread.start()
        try:
            tag, payload = result_q.get(timeout=self.timeout_s)
        except queue.Empty:
            abandoned.set()
            self.timeouts += 1
            msg = f"ES call timed out after {self.timeout_s:.1f}s"
            logger.warning("%s", msg)
            return None, False, msg, True

        if tag == "ok":
            return payload, True, None, False

        exc = payload
        if isinstance(exc, _FATAL_REWARD_EXCEPTIONS):
            raise exc
        if isinstance(exc, TimeoutError):
            self.timeouts += 1
        msg = f"{type(exc).__name__}: {exc}"
        logger.warning("ES scoring/environment call failed (%s); excluding candidate", msg)
        return None, False, msg, isinstance(exc, TimeoutError)

    def score_batch(
        self,
        reward_fn: Callable[..., Any] | None,
        completions: Sequence[str],
        batch_rows: Sequence[Mapping[str, Any]],
        *,
        reward_spec: str | None = None,
    ) -> tuple[list[float], bool, str | None]:
        """Score one candidate's completions; returns ``(scores, valid, error_msg)``."""
        comp_list = list(completions)
        rows_list = [dict(r) for r in batch_rows]

        active_spec = reward_spec if reward_spec is not None else self.reward_spec
        if active_spec is not None and not _reward_spec_is_subproc_safe(active_spec):
            active_spec = None

        rows_picklable = _is_picklable(rows_list)
        use_spec_subproc = active_spec is not None and rows_picklable
        use_fn_subproc = (
            not use_spec_subproc
            and reward_fn is not None
            and rows_picklable
            and _is_spawn_picklable_callable(reward_fn)
        )

        if (use_spec_subproc or use_fn_subproc) and self._ensure_subproc():
            self.last_used_subprocess = True
            assert self._req_q is not None and self._resp_q is not None and self._proc is not None
            if use_spec_subproc:
                self._req_q.put(("spec", active_spec, comp_list, rows_list))
            else:
                self._req_q.put(("fn", reward_fn, comp_list, rows_list))
            deadline = time.monotonic() + self.timeout_s
            msg: Any = None
            got_msg = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                try:
                    msg = self._resp_q.get(timeout=min(0.1, remaining))
                    got_msg = True
                    break
                except queue.Empty:
                    if not self._proc.is_alive():
                        with contextlib.suppress(queue.Empty):
                            msg = self._resp_q.get_nowait()
                            got_msg = True
                            break
                        code = self._proc.exitcode
                        self._kill_subproc()
                        err = f"ES reward worker subprocess died unexpectedly (exitcode={code})"
                        logger.warning("%s; excluding candidate", err)
                        return [], False, err

            if not got_msg:
                self.timeouts += 1
                err = f"ES reward evaluation timed out after {self.timeout_s:.1f}s"
                logger.warning("%s; terminating reward worker and excluding candidate", err)
                self._kill_subproc()
                return [], False, err

            tag = msg[0]
            if tag == "ok":
                scores = list(msg[1])
            elif tag == "exc":
                exc = msg[1]
                if isinstance(exc, _FATAL_REWARD_EXCEPTIONS):
                    raise exc
                if isinstance(exc, TimeoutError):
                    self.timeouts += 1
                err = f"{type(exc).__name__}: {exc}"
                logger.warning("ES reward evaluation failed (%s); excluding candidate", err)
                return [], False, err
            else:
                _, cls_name, text, is_fatal = msg
                err = f"{cls_name}: {text}"
                if is_fatal:
                    raise RuntimeError(f"Fatal ES reward error ({err})")
                logger.warning("ES reward evaluation failed (%s); excluding candidate", err)
                return [], False, err
        else:
            self.last_used_subprocess = False
            fn_to_call = reward_fn
            if fn_to_call is None and active_spec is not None:
                from actuator.probes.reward import reward_functions

                funcs, weights = reward_functions(active_spec, rows_list, training=True)
                fn_to_call = _combine_weighted_rewards(funcs, weights)
            if fn_to_call is None:
                raise ValueError("score_batch requires either reward_fn or reward_spec")
            scores, ok, err, _timed_out = self._run_in_daemon_thread(
                _call_reward_once, fn_to_call, comp_list, rows_list
            )
            if not ok or scores is None:
                return [], False, err

        if any(not math.isfinite(s) for s in scores):
            return scores, False, "reward function produced non-finite score(s)"
        return scores, True, None

    def run_call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_timeout_finish: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> tuple[Any, bool, str | None]:
        """Run an environment call under ``timeout_s``; returns ``(result, ok, error_msg)``."""
        val, ok, err, _timed_out = self._run_in_daemon_thread(
            fn, *args, on_timeout_finish=on_timeout_finish, **kwargs
        )
        return val, ok, err

    def run_env_call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_timeout_finish: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> tuple[Any, bool, str | None, bool]:
        """Run an environment call under ``timeout_s``; returns ``(result, ok, err, timed_out)``."""
        return self._run_in_daemon_thread(
            fn, *args, on_timeout_finish=on_timeout_finish, **kwargs
        )

    def close(self) -> None:
        self._kill_subproc()


def _combine_weighted_rewards(
    funcs: Sequence[Callable[..., Any]],
    weights: Sequence[float] | None,
) -> Callable[..., list[float]]:
    """Combine Actuator ``reward_functions(...)`` outputs into one TRL-style callable.

    Routes every constituent reward (including weighted simple ``(response, target)`` callables)
    through :func:`_call_reward_once` before applying weights as a weighted sum matching
    Actuator's evaluation scorer and TRL GRPO.
    """
    w_list = [1.0] * len(funcs) if weights is None else [float(w) for w in weights]
    if len(funcs) != len(w_list):
        raise ValueError(
            f"reward functions length ({len(funcs)}) does not match weights length ({len(w_list)})"
        )
    if len(funcs) == 1 and w_list[0] == 1.0:
        return funcs[0]

    def combined(
        completions: list[Any],
        prompts: list[Any] | None = None,
        **columns: Any,
    ) -> list[float]:
        n = len(completions)
        if n == 0:
            return []
        comp_texts = [_completion_to_text(c) for c in completions]
        batch_rows: list[dict[str, Any]] = []
        for idx in range(n):
            row: dict[str, Any] = {}
            if prompts is not None and idx < len(prompts):
                row["prompt"] = prompts[idx]
            for key, col_vals in columns.items():
                if (
                    isinstance(col_vals, Sequence)
                    and not isinstance(col_vals, (str, bytes))
                    and idx < len(col_vals)
                ):
                    row[key] = col_vals[idx]
            batch_rows.append(row)

        acc = [0.0] * n
        for fn, weight in zip(funcs, w_list, strict=True):
            vals = _call_reward_once(fn, comp_texts, batch_rows)
            for idx, score in enumerate(vals):
                if not math.isfinite(score):
                    acc[idx] = math.nan
                elif math.isfinite(acc[idx]):
                    acc[idx] += weight * score
        return acc

    return combined


# ---------------------------------------------------------------------------
# Telemetry, atomic I/O, and checkpoint helpers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _atomic_save_model(pool: ESWorkerPool, dest_dir: Path) -> Path:
    """Save weights into a sibling staging dir and atomically swap into ``dest_dir``."""
    dest_dir = Path(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.es-tmp-", dir=str(dest_dir.parent)))
    try:
        pool.save_pretrained(staging)
        if not dest_dir.exists():
            os.replace(staging, dest_dir)
            return dest_dir
        # Destination already exists: replace files cleanly inside dest_dir.
        for item in staging.iterdir():
            target = dest_dir / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))
        shutil.rmtree(staging, ignore_errors=True)
        return dest_dir
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _rotate_checkpoints(
    ckpt_root: Path,
    *,
    limit: int,
    keep_dir: Path | None = None,
) -> None:
    if not ckpt_root.is_dir():
        return
    pattern = re.compile(r"^checkpoint-(\d+)$")
    found: list[tuple[int, Path]] = []
    for child in ckpt_root.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match:
            found.append((int(match.group(1)), child))
    found.sort(key=lambda pair: pair[0])

    protected = keep_dir.resolve() if keep_dir is not None else None
    removable = [p for _, p in found if protected is None or p.resolve() != protected]
    excess = len(found) - int(limit)
    for old_dir in removable[: max(0, excess)]:
        shutil.rmtree(old_dir, ignore_errors=True)


def _load_resume_state(checkpoint_dir: Path) -> dict[str, Any]:
    state_path = checkpoint_dir / _STATE_FILE
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); resuming from step 0", state_path, exc)
        return {}


# ---------------------------------------------------------------------------
# Multi-turn environment episode driver
# ---------------------------------------------------------------------------


def _task_to_row_dict(task: Any) -> dict[str, Any]:
    """Convert an ``EnvironmentTask`` or mapping row into a plain dict for reward scoring."""
    from actuator.probes.envs.base import EnvironmentTask

    if isinstance(task, EnvironmentTask):
        data = dict(task.metadata)
        data.setdefault("prompt", task.to_messages() if task.system_prompt else task.prompt)
        if task.answer is not None:
            data.setdefault("answer", task.answer)
        data.setdefault("task_id", task.task_id)
        return data
    return dict(task)


def _episode_active(ep: Mapping[str, Any]) -> bool:
    return (
        not ep["terminated"]
        and not ep["truncated"]
        and not ep["failed"]
        and not ep.get("poisoned", False)
    )


def _abandon_poisoned_episode(
    environment: Any,
    ep: dict[str, Any],
    *,
    error: str | None,
    timeout_s: float,
) -> None:
    """Mark a timed-out episode poisoned/abandoned and close its handle safely off-thread."""
    ep["failed"] = True
    ep["poisoned"] = True
    ep["error"] = error
    ep["reward"] = math.nan
    poisoned_state = ep.get("state")
    ep["state"] = None
    if poisoned_state is not None:

        def _bg_close() -> None:
            with contextlib.suppress(Exception):
                environment.close_episode(poisoned_state)

        t = threading.Thread(target=_bg_close, name="es-env-poison-close", daemon=True)
        t.start()
        t.join(timeout=min(0.5, max(0.05, float(timeout_s))))


def _build_env_episode(
    environment: Any,
    row: Mapping[str, Any],
    *,
    system_prompt: str | None,
    scorer: _TimeoutScorer,
) -> dict[str, Any]:
    from actuator.probes.envs.base import EnvironmentTask

    task: Any = row
    if isinstance(row, EnvironmentTask):
        messages = row.to_messages()
    else:
        raw_prompt = _row_prompt(row)
        if isinstance(raw_prompt, Sequence) and not isinstance(raw_prompt, (str, bytes)):
            messages = [dict(m) for m in raw_prompt if isinstance(m, Mapping)]
        else:
            messages = [{"role": "user", "content": str(raw_prompt)}]
        if system_prompt and (not messages or messages[0].get("role") != "system"):
            messages.insert(0, {"role": "system", "content": system_prompt})

    def _close_late_reset(late_state: Any) -> None:
        if late_state is not None:
            with contextlib.suppress(Exception):
                environment.close_episode(late_state)

    state, ok, err, timed_out = scorer.run_env_call(
        environment.reset, task, on_timeout_finish=_close_late_reset
    )
    failed = not ok
    if ok and isinstance(state, Mapping):
        init_obs = state.get("initial_observation")
        if isinstance(init_obs, str) and init_obs.strip():
            messages.append({"role": "user", "content": init_obs})

    return {
        "task": task,
        "row": _task_to_row_dict(row),
        "state": None if timed_out else state,
        "messages": messages,
        "terminated": False,
        "truncated": False,
        "failed": failed,
        "poisoned": bool(timed_out),
        "error": err,
        "reward": math.nan if failed else 0.0,
        "turns": 0,
        "last_response": "",
        "gen_chars": 0,
    }


def _finalize_env_episodes(
    environment: Any,
    episodes: Sequence[dict[str, Any]],
    *,
    scorer: _TimeoutScorer,
    extra_reward_fn: Callable[..., Any] | None = None,
    extra_reward_spec: str | None = None,
) -> str | None:
    """Score truncated (non-terminated) episodes and compose any explicit ``extra_reward_fn``.

    Must be called BEFORE ``environment.close_episode(...)`` so truncated episodes are graded
    against live environment state.
    """
    last_error: str | None = None
    for ep in episodes:
        if ep["failed"] or ep.get("poisoned"):
            if ep.get("error"):
                last_error = str(ep["error"])
            continue
        # Score any episode that was truncated locally (turns >= max_turns) or never terminated.
        if not ep["terminated"]:
            raw, ok, err, timed_out = scorer.run_env_call(
                environment.score,
                ep["state"],
                ep["last_response"],
                ep["task"],
            )
            if timed_out:
                _abandon_poisoned_episode(
                    environment, ep, error=err, timeout_s=scorer.timeout_s
                )
                last_error = err or last_error
                continue
            if not ok:
                ep["failed"] = True
                ep["error"] = err
                ep["reward"] = math.nan
                last_error = err or last_error
                continue
            val = _coerce_reward_score(raw)
            if not math.isfinite(val):
                ep["failed"] = True
                ep["error"] = "environment.score returned non-finite reward"
                ep["reward"] = math.nan
                last_error = ep["error"]
                continue
            ep["reward"] = val

    if extra_reward_fn is not None or extra_reward_spec is not None:
        valid_eps = [ep for ep in episodes if not ep["failed"] and not ep.get("poisoned")]
        if valid_eps:
            completions = [ep["last_response"] for ep in valid_eps]
            rows = [ep["row"] for ep in valid_eps]
            extra_scores, ok, err = scorer.score_batch(
                extra_reward_fn, completions, rows, reward_spec=extra_reward_spec
            )
            if not ok:
                for ep in valid_eps:
                    ep["failed"] = True
                    ep["error"] = err
                    ep["reward"] = math.nan
                last_error = err or last_error
            else:
                for ep, ex_val in zip(valid_eps, extra_scores, strict=True):
                    if not math.isfinite(ex_val):
                        ep["failed"] = True
                        ep["error"] = "explicit reward returned non-finite score"
                        ep["reward"] = math.nan
                        last_error = ep["error"]
                    else:
                        ep["reward"] = float(ep["reward"]) + float(ex_val)

    return last_error


def _evaluate_env_base(
    pool: ESWorkerPool,
    environment: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    config: ESRunConfig,
    system_prompt: str | None,
    scorer: _TimeoutScorer,
    iter_seed: int,
    extra_reward_fn: Callable[..., Any] | None = None,
    extra_reward_spec: str | None = None,
) -> float | None:
    from actuator.probes.envs.tool_call import parse_tool_calls

    if not rows:
        return None
    tokenizer = pool.tokenizer
    tools_schema = list(getattr(environment, "tools_schema", ()) or ())
    max_turns = max(1, min(int(config.max_turns), int(getattr(environment, "max_turns", 1) or 1)))
    episodes = [
        _build_env_episode(environment, row, system_prompt=system_prompt, scorer=scorer)
        for row in rows
    ]

    try:
        for turn in range(max_turns):
            active = [ep for ep in episodes if _episode_active(ep)]
            if not active:
                break
            prompts = [
                _format_messages_or_prompt(
                    tokenizer,
                    ep["messages"],
                    system_prompt=None,
                    tools_schema=tools_schema or None,
                    enable_thinking=config.enable_thinking,
                )
                for ep in active
            ]
            turn_seed = splitmix64(iter_seed, turn) if config.temperature > 0.0 else None
            completions = pool.generate_base(
                prompts,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                stop=config.stop,
                seed=turn_seed,
            )
            for ep, response in zip(active, completions, strict=True):
                ep["last_response"] = response
                ep["turns"] += 1
                ep["messages"].append({"role": "assistant", "content": response})
                tool_calls = (
                    parse_tool_calls(response) if getattr(environment, "multi_turn", False) else []
                )
                step_res, ok, err, timed_out = scorer.run_env_call(
                    environment.step,
                    ep["state"],
                    response,
                    tool_calls or None,
                )
                if timed_out:
                    _abandon_poisoned_episode(
                        environment,
                        ep,
                        error=err or "environment.step timed out",
                        timeout_s=scorer.timeout_s,
                    )
                    continue
                if not ok or step_res is None:
                    ep["failed"] = True
                    ep["error"] = err or "environment.step returned None"
                    ep["reward"] = math.nan
                    continue
                env_done = bool(getattr(step_res, "done", True))
                if env_done:
                    ep["terminated"] = True
                    val = _coerce_reward_score(getattr(step_res, "reward", 0.0))
                    if not math.isfinite(val):
                        ep["failed"] = True
                        ep["error"] = "environment.step returned non-finite terminal reward"
                        ep["reward"] = math.nan
                    else:
                        ep["reward"] = val
                elif ep["turns"] >= max_turns:
                    # Truncated locally before env signaled done; _finalize_env_episodes scores it.
                    ep["truncated"] = True
                else:
                    obs = str(getattr(step_res, "observation", "") or "")
                    role = "tool" if getattr(step_res, "tool_results", None) else "user"
                    ep["messages"].append({"role": role, "content": obs})

        _finalize_env_episodes(
            environment,
            episodes,
            scorer=scorer,
            extra_reward_fn=extra_reward_fn,
            extra_reward_spec=extra_reward_spec,
        )
    finally:
        for ep in episodes:
            if ep["state"] is None or ep.get("poisoned"):
                continue
            try:
                environment.close_episode(ep["state"])
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring close_episode error during eval: %s", exc)

    valid_rewards = [ep["reward"] for ep in episodes if not ep["failed"] and math.isfinite(ep["reward"])]
    if not valid_rewards:
        return None
    return math.fsum(valid_rewards) / len(valid_rewards)


def _run_multi_turn_step(
    pool: ESWorkerPool,
    environment: Any,
    tokenizer: Any,
    batch_rows: Sequence[Mapping[str, Any]],
    tasks: Sequence[tuple[int, float]],
    *,
    config: ESRunConfig,
    system_prompt: str | None,
    scorer: _TimeoutScorer,
    iter_seed: int,
    extra_reward_fn: Callable[..., Any] | None = None,
    extra_reward_spec: str | None = None,
) -> tuple[list[float], list[bool], list[int], str | None]:
    """Run one ES iteration of multi-turn environment rollouts across all ``len(tasks)`` members."""
    from actuator.probes.envs.tool_call import parse_tool_calls

    tools_schema = list(getattr(environment, "tools_schema", ()) or ())
    max_turns = max(
        1,
        min(
            int(config.max_turns),
            int(getattr(environment, "max_turns", 1) or 1),
        ),
    )
    n_samples = max(1, int(config.n_samples))
    expanded_rows = [row for row in batch_rows for _ in range(n_samples)]
    episodes_by_member: dict[int, list[dict[str, Any]]] = {}

    def _init_member(member_id: int) -> list[str]:
        eps = [
            _build_env_episode(environment, row, system_prompt=system_prompt, scorer=scorer)
            for row in expanded_rows
        ]
        episodes_by_member[member_id] = eps
        return [
            _format_messages_or_prompt(
                tokenizer,
                ep["messages"],
                system_prompt=None,
                tools_schema=tools_schema or None,
                enable_thinking=config.enable_thinking,
            )
            for ep in eps
            if _episode_active(ep)
        ]

    def _step_member(member_id: int, completions: list[str]) -> tuple[list[str], bool]:
        eps = episodes_by_member[member_id]
        active = [ep for ep in eps if _episode_active(ep)]
        next_prompts: list[str] = []
        for ep, response in zip(active, completions, strict=True):
            ep["last_response"] = response
            ep["gen_chars"] += len(response)
            ep["turns"] += 1
            ep["messages"].append({"role": "assistant", "content": response})
            tool_calls = parse_tool_calls(response)
            step_res, ok, err, timed_out = scorer.run_env_call(
                environment.step,
                ep["state"],
                response,
                tool_calls or None,
            )
            if timed_out:
                _abandon_poisoned_episode(
                    environment,
                    ep,
                    error=err or "environment.step timed out",
                    timeout_s=scorer.timeout_s,
                )
                continue
            if not ok or step_res is None:
                ep["failed"] = True
                ep["error"] = err or "environment.step returned None"
                ep["reward"] = math.nan
                continue
            env_done = bool(getattr(step_res, "done", True))
            if env_done:
                ep["terminated"] = True
                val = _coerce_reward_score(getattr(step_res, "reward", 0.0))
                if not math.isfinite(val):
                    ep["failed"] = True
                    ep["error"] = "environment.step returned non-finite terminal reward"
                    ep["reward"] = math.nan
                else:
                    ep["reward"] = val
            elif ep["turns"] >= max_turns:
                # Truncated locally before env signaled done; scored before close_episode below.
                ep["truncated"] = True
            else:
                obs = str(getattr(step_res, "observation", "") or "")
                role = "tool" if getattr(step_res, "tool_results", None) else "user"
                ep["messages"].append({"role": role, "content": obs})
                next_prompts.append(
                    _format_messages_or_prompt(
                        tokenizer,
                        ep["messages"],
                        system_prompt=None,
                        tools_schema=tools_schema or None,
                        enable_thinking=config.enable_thinking,
                    )
                )
        return next_prompts, len(next_prompts) == 0

    member_rewards: list[float] = []
    member_valid: list[bool] = []
    gen_lengths: list[int] = []
    last_error: str | None = None
    try:
        pool.evaluate_multi_turn(
            tasks,
            sigma=config.sigma,
            init_member=_init_member,
            step_member=_step_member,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            stop=config.stop,
            iter_seed=iter_seed,
        )
        for member_id in range(len(tasks)):
            eps = episodes_by_member.get(member_id, [])
            err = _finalize_env_episodes(
                environment,
                eps,
                scorer=scorer,
                extra_reward_fn=extra_reward_fn,
                extra_reward_spec=extra_reward_spec,
            )
            if err:
                last_error = err
            for ep in eps:
                gen_lengths.append(ep["gen_chars"])
            if not eps or any(ep["failed"] or not math.isfinite(ep["reward"]) for ep in eps):
                member_rewards.append(math.nan)
                member_valid.append(False)
            else:
                # Average n_samples per prompt, then average across prompts.
                n_prompts = len(batch_rows)
                prompt_means = [
                    math.fsum(
                        eps[p_idx * n_samples + s_idx]["reward"] for s_idx in range(n_samples)
                    )
                    / n_samples
                    for p_idx in range(n_prompts)
                ]
                member_rewards.append(math.fsum(prompt_means) / len(prompt_means))
                member_valid.append(True)
    finally:
        for eps in episodes_by_member.values():
            for ep in eps:
                if ep["state"] is None or ep.get("poisoned"):
                    continue
                try:
                    environment.close_episode(ep["state"])
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Ignoring close_episode error: %s", exc)

    return member_rewards, member_valid, gen_lengths, last_error


def _filter_valid_candidates(
    tasks: Sequence[tuple[int, float]],
    rewards: Sequence[float],
    valid_flags: Sequence[bool],
    *,
    antithetic: bool,
    last_error: str | None = None,
) -> tuple[list[tuple[int, float]], list[float]]:
    """Filter failed/non-finite candidates (and their antithetic partners) before reward shaping.

    Raises :class:`RuntimeError` loudly if >50% of candidates failed or fewer than 2 valid
    candidates remain (never masks widespread scoring failure as a fake zero-variance step).
    """
    n_total = len(tasks)
    if len(rewards) != n_total or len(valid_flags) != n_total:
        raise ValueError("Candidate tasks, rewards, and valid_flags must have matching lengths")

    effective_valid = [bool(v) and math.isfinite(r) for r, v in zip(rewards, valid_flags, strict=True)]
    failed_count = sum(1 for v in effective_valid if not v)
    err_detail = f" (last error: {last_error})" if last_error else ""
    if failed_count == n_total or failed_count > n_total / 2.0:
        raise RuntimeError(
            f"ES scoring failed for {failed_count}/{n_total} candidates{err_detail}"
        )

    if antithetic:
        bad_seeds = {
            int(tasks[idx][0]) for idx, is_ok in enumerate(effective_valid) if not is_ok
        }
        kept_indices = [
            idx
            for idx, is_ok in enumerate(effective_valid)
            if is_ok and int(tasks[idx][0]) not in bad_seeds
        ]
    else:
        kept_indices = [idx for idx, is_ok in enumerate(effective_valid) if is_ok]

    if len(kept_indices) < 2:
        raise RuntimeError(
            f"ES scoring left only {len(kept_indices)}/{n_total} valid candidates after "
            f"excluding failed evaluations/antithetic partners{err_detail}"
        )

    return [tasks[i] for i in kept_indices], [float(rewards[i]) for i in kept_indices]


# ---------------------------------------------------------------------------
# Main training loop & recipe bridge
# ---------------------------------------------------------------------------


def train_es(
    config: ESRunConfig,
    *,
    train_rows: Sequence[Mapping[str, Any]],
    reward_fn: Callable[..., Any] | None = None,
    reward_spec: str | None = None,
    environment: Any = None,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ESRunResult:
    """Run Evolution Strategies training over single-turn rewards or multi-turn environments."""
    config.validate()
    if reward_fn is None and not reward_spec and environment is None:
        raise ValueError("train_es requires either reward_fn, reward_spec, or environment")

    rows: list[Mapping[str, Any]] = list(train_rows)
    if not rows and environment is not None:
        rows = list(environment.dataset_rows())
    if not rows:
        raise ValueError("train_es received zero training rows")

    if reward_fn is None and reward_spec:
        from actuator.probes.reward import reward_functions

        funcs, weights = reward_functions(str(reward_spec), rows, training=True)
        reward_fn = _combine_weighted_rewards(funcs, weights)

    subproc_reward_spec = str(reward_spec) if _reward_spec_is_subproc_safe(reward_spec) else None

    backend = resolve_rollout_backend(
        config.rollout_backend,
        param_space=config.param_space,
        device=config.device,
    )
    artifact_kind: Literal["hf_model", "peft_adapter"] = (
        "peft_adapter" if config.param_space == "lora" else "hf_model"
    )

    output_dir = Path(config.output_dir)
    run_dir = Path(config.run_dir) if config.run_dir is not None else output_dir.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / _METRICS_FILE
    progress_path = run_dir / _PROGRESS_FILE
    stop_path = run_dir / _STOP_FILE
    ckpt_root = run_dir / "checkpoints"

    # Resume state if requested.
    start_step = 0
    data_cursor = 0
    best_reward_mean: float | None = None
    best_step: int | None = None
    best_ckpt_dir: Path | None = None
    total_rollouts = 0
    zero_variance_steps = 0
    model_to_load = config.model
    resume_adapter_dir: str | None = None
    resume_dir: Path | None = None
    resume_sr_step: int | None = None

    if config.resume_from_checkpoint is not None:
        resume_dir = Path(config.resume_from_checkpoint)
        if not resume_dir.is_dir():
            raise FileNotFoundError(
                f"resume_from_checkpoint directory does not exist: {resume_dir}"
            )
        state = _load_resume_state(resume_dir)
        start_step = int(state.get("step", 0))
        data_cursor = int(state.get("data_cursor", 0))
        best_reward_mean = _finite(state.get("best_reward_mean"))
        best_step = int(state["best_step"]) if isinstance(state.get("best_step"), int) else None
        total_rollouts = int(state.get("total_rollouts", 0))
        zero_variance_steps = int(state.get("zero_variance_steps", 0))
        if isinstance(state.get("sr_step"), int):
            resume_sr_step = int(state["sr_step"])

        saved_tp_size = state.get("tp_size")
        has_master_files = any(
            p.name.startswith(_MASTER_WEIGHT_PREFIX) for p in resume_dir.iterdir() if p.is_file()
        )
        if (
            config.master_weights == "fp32_cpu"
            and has_master_files
            and isinstance(saved_tp_size, int)
            and saved_tp_size != int(config.tp_size)
        ):
            raise RuntimeError(
                f"Cannot resume FP32 ES master weights from {resume_dir}: "
                f"checkpoint saved with tp_size={saved_tp_size}, requested tp_size={config.tp_size}"
            )

        if config.param_space == "lora":
            # Keep base model ID and load the saved PEFT adapter via PeftModel.from_pretrained.
            model_to_load = config.model
            resume_adapter_dir = str(resume_dir)
        else:
            model_to_load = str(resume_dir)
            resume_adapter_dir = None
        logger.info("Resuming ES run from %s at step %d", resume_dir, start_step)

    worker_cfg = WorkerConfig(
        model=model_to_load,
        tokenizer=config.tokenizer,
        backend=backend,
        param_space=config.param_space,
        master_weights=config.master_weights,
        noise_mode=config.noise_mode,
        dtype=config.dtype,
        device=config.device,
        quantization=config.quantization,
        trust_remote_code=config.trust_remote_code,
        chat_template=config.chat_template,
        seed=config.seed,
        tp_size=config.tp_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        enforce_eager=config.enforce_eager,
        eval_batch_size=config.eval_batch_size,
        mini_batch_size=config.mini_batch_size,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_target_modules=config.lora_target_modules,
        resume_adapter_dir=resume_adapter_dir,
    )

    # Graceful SIGINT / SIGTERM handling (main thread only).
    stop_signal_name: list[str] = []
    prev_sigint: Any = None
    prev_sigterm: Any = None
    installed_signals = False
    if threading.current_thread() is threading.main_thread():

        def _on_signal(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            stop_signal_name.append(sig_name)
            if len(stop_signal_name) == 1:
                logger.info("Received %s; stopping ES cleanly after current step", sig_name)
            else:
                logger.warning("Received second %s; aborting worker wait immediately", sig_name)

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
        installed_signals = True

    scorer = _TimeoutScorer(config.reward_timeout_s)
    started_mono = time.monotonic()
    time_left = TimeLeft(start_step, started_mono)
    history: list[dict[str, Any]] = []
    initial_eval_reward: float | None = None
    final_eval_reward: float | None = None
    final_reward_mean: float | None = None
    peak_vram_gib: float | None = None
    last_zero_var_skipped = False
    steps_completed = start_step
    stopped_early = False
    stop_reason: str | None = None

    eval_row_list: list[Mapping[str, Any]] = list(eval_rows) if eval_rows else []
    use_multi_turn = environment is not None and bool(getattr(environment, "multi_turn", False))

    # Compose environment reward + explicit reward_fn additively in both single-turn and multi-turn.
    env_single_turn_fn: Callable[..., Any] | None = None
    explicit_single_turn_fn: Callable[..., Any] | None = None
    explicit_single_turn_spec: str | None = None
    extra_multi_turn_reward_fn: Callable[..., Any] | None = None
    extra_multi_turn_reward_spec: str | None = None
    if use_multi_turn:
        extra_multi_turn_reward_fn = reward_fn
        extra_multi_turn_reward_spec = subproc_reward_spec
    else:
        if environment is not None:
            env_single_turn_fn = environment.reward_func()
        if reward_fn is not None or subproc_reward_spec is not None:
            explicit_single_turn_fn = reward_fn
            explicit_single_turn_spec = subproc_reward_spec

    def _score_single_turn(
        completions: Sequence[str],
        batch_rows_arg: Sequence[Mapping[str, Any]],
    ) -> tuple[list[float], bool, str | None]:
        if env_single_turn_fn is not None and (
            explicit_single_turn_fn is not None or explicit_single_turn_spec is not None
        ):
            s1, ok1, err1 = scorer.score_batch(
                env_single_turn_fn, completions, batch_rows_arg, reward_spec=None
            )
            if not ok1:
                return [], False, err1
            s2, ok2, err2 = scorer.score_batch(
                explicit_single_turn_fn,
                completions,
                batch_rows_arg,
                reward_spec=explicit_single_turn_spec,
            )
            if not ok2:
                return [], False, err2
            combined = [float(a) + float(b) for a, b in zip(s1, s2, strict=True)]
            if any(not math.isfinite(v) for v in combined):
                return combined, False, "reward function produced non-finite score(s)"
            return combined, True, None
        if env_single_turn_fn is not None:
            return scorer.score_batch(
                env_single_turn_fn, completions, batch_rows_arg, reward_spec=None
            )
        return scorer.score_batch(
            explicit_single_turn_fn,
            completions,
            batch_rows_arg,
            reward_spec=explicit_single_turn_spec,
        )

    def _track_vram(val: float | None) -> float | None:
        nonlocal peak_vram_gib
        fin = _finite(val)
        if fin is not None:
            peak_vram_gib = fin if peak_vram_gib is None else max(peak_vram_gib, fin)
        return fin

    try:
        with ESWorkerPool(
            worker_cfg,
            num_workers=config.num_workers,
            stop_check=lambda: len(stop_signal_name) >= 2,
        ) as pool:
            if resume_dir is not None:
                pool.load_master_state(resume_dir, sr_step=resume_sr_step)

            tokenizer = pool.tokenizer

            def _eval_heldout(eval_seed: int) -> float | None:
                if not eval_row_list:
                    return None
                if use_multi_turn:
                    return _evaluate_env_base(
                        pool,
                        environment,
                        eval_row_list,
                        config=config,
                        system_prompt=system_prompt,
                        scorer=scorer,
                        iter_seed=eval_seed,
                        extra_reward_fn=extra_multi_turn_reward_fn,
                        extra_reward_spec=extra_multi_turn_reward_spec,
                    )
                eval_prompts = [
                    _format_messages_or_prompt(
                        tokenizer,
                        _row_prompt(r),
                        system_prompt=system_prompt,
                        enable_thinking=config.enable_thinking,
                    )
                    for r in eval_row_list
                ]
                completions = pool.generate_base(
                    eval_prompts,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    stop=config.stop,
                    seed=eval_seed if config.temperature > 0.0 else None,
                )
                scores, ok, _err = _score_single_turn(completions, eval_row_list)
                finite_scores = [s for s in scores if math.isfinite(s)] if ok else []
                if not finite_scores:
                    return None
                return math.fsum(finite_scores) / len(finite_scores)

            if eval_row_list and start_step == 0:
                initial_eval_reward = _eval_heldout(splitmix64(config.seed, 0))

            n_samples = max(1, int(config.n_samples))

            for step in range(start_step + 1, config.steps + 1):
                if stop_path.exists():
                    stopped_early = True
                    stop_reason = "stop_file"
                    break
                if stop_signal_name:
                    stopped_early = True
                    stop_reason = f"signal:{stop_signal_name[0]}"
                    break

                step_t0 = time.monotonic()
                iter_seed = splitmix64(config.seed, step)

                # Deterministic Common Random Numbers (CRN) batch selection for this iteration.
                batch_rows: list[Mapping[str, Any]] = []
                for _ in range(min(config.batch_size, len(rows))):
                    batch_rows.append(rows[data_cursor % len(rows)])
                    data_cursor += 1

                tasks = sample_iteration_tasks(
                    iteration_seed=iter_seed,
                    population_size=config.population_size,
                    antithetic=config.antithetic,
                )

                gen_lengths: list[int] = []
                member_rewards: list[float] = []
                member_valid: list[bool] = []
                last_error: str | None = None

                if use_multi_turn:
                    member_rewards, member_valid, gen_lengths, last_error = _run_multi_turn_step(
                        pool,
                        environment,
                        tokenizer,
                        batch_rows,
                        tasks,
                        config=config,
                        system_prompt=system_prompt,
                        scorer=scorer,
                        iter_seed=iter_seed,
                        extra_reward_fn=extra_multi_turn_reward_fn,
                        extra_reward_spec=extra_multi_turn_reward_spec,
                    )
                else:
                    formatted_prompts = [
                        _format_messages_or_prompt(
                            tokenizer,
                            _row_prompt(row),
                            system_prompt=system_prompt,
                            enable_thinking=config.enable_thinking,
                        )
                        for row in batch_rows
                    ]
                    expanded_prompts = [p for p in formatted_prompts for _ in range(n_samples)]
                    expanded_rows = [r for r in batch_rows for _ in range(n_samples)]
                    gen_seed = splitmix64(iter_seed, 99991) if config.temperature > 0.0 else None
                    completions_by_member = pool.evaluate_single_turn(
                        tasks,
                        expanded_prompts,
                        sigma=config.sigma,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        stop=config.stop,
                        gen_seed=gen_seed,
                    )
                    n_prompts = len(batch_rows)
                    for completions in completions_by_member:
                        for text in completions:
                            gen_lengths.append(len(text))
                        scores, ok, err = _score_single_turn(completions, expanded_rows)
                        if not ok or len(scores) != len(expanded_rows):
                            member_rewards.append(math.nan)
                            member_valid.append(False)
                            if err:
                                last_error = err
                        else:
                            # Average n_samples per prompt, then average across prompts.
                            prompt_means = [
                                math.fsum(
                                    scores[p_idx * n_samples : (p_idx + 1) * n_samples]
                                )
                                / n_samples
                                for p_idx in range(n_prompts)
                            ]
                            member_rewards.append(math.fsum(prompt_means) / len(prompt_means))
                            member_valid.append(True)

                total_rollouts += len(tasks) * len(batch_rows) * n_samples

                # Exclude failed/non-finite candidates (and antithetic partners) — never coerce to 0.0!
                valid_tasks, valid_rewards = _filter_valid_candidates(
                    tasks,
                    member_rewards,
                    member_valid,
                    antithetic=config.antithetic,
                    last_error=last_error,
                )

                # Reward statistics & shaping over valid candidates
                r_mean = math.fsum(valid_rewards) / len(valid_rewards)
                r_var = math.fsum((r - r_mean) ** 2 for r in valid_rewards) / len(valid_rewards)
                r_std = math.sqrt(r_var)
                r_min = min(valid_rewards)
                r_max = max(valid_rewards)
                gen_len_mean = (
                    math.fsum(gen_lengths) / len(gen_lengths) if gen_lengths else 0.0
                )

                coeffs, zero_var_skipped = shape_rewards(
                    valid_rewards, mode=config.reward_shaping
                )
                last_zero_var_skipped = bool(zero_var_skipped)
                if zero_var_skipped:
                    zero_variance_steps += 1
                else:
                    pool.apply_update(
                        tasks=valid_tasks,
                        coeffs=coeffs,
                        alpha=config.alpha,
                        population_size=len(valid_tasks),
                        antithetic=config.antithetic,
                    )
                    if (
                        config.num_workers > 1
                        and config.checksum_every > 0
                        and step % config.checksum_every == 0
                    ):
                        pool.verify_parity()

                # Optional periodic held-out evaluation
                eval_reward: float | None = None
                if (
                    eval_row_list
                    and config.eval_every > 0
                    and step % config.eval_every == 0
                ):
                    eval_reward = _eval_heldout(splitmix64(config.seed, step + 10_000_000))
                    final_eval_reward = eval_reward

                steps_completed = step
                final_reward_mean = r_mean
                tracked_metric = eval_reward if eval_reward is not None else r_mean
                is_new_best = best_reward_mean is None or tracked_metric > best_reward_mean
                if is_new_best:
                    best_reward_mean = tracked_metric
                    best_step = step

                # Rolling checkpoints & best-model tracking
                should_save_ckpt = (config.save_steps > 0 and step % config.save_steps == 0) or (
                    config.select_best and is_new_best
                )
                if should_save_ckpt:
                    ckpt_dir = ckpt_root / f"checkpoint-{step}"
                    _atomic_save_model(pool, ckpt_dir)
                    master_meta = pool.save_master_state(ckpt_dir)
                    raw_master_files = master_meta.get("master_weights_files")
                    master_files: list[str] = (
                        [str(f) for f in raw_master_files if isinstance(f, str) and f]
                        if isinstance(raw_master_files, list)
                        else []
                    )
                    saved_one = master_meta.get("saved_master_file")
                    if isinstance(saved_one, str) and saved_one and saved_one not in master_files:
                        master_files.append(saved_one)
                    _atomic_write_json(
                        ckpt_dir / _STATE_FILE,
                        {
                            "step": step,
                            "seed": config.seed,
                            "data_cursor": data_cursor,
                            "sr_step": int(master_meta.get("sr_step", 0)),
                            "num_workers": int(config.num_workers),
                            "tp_size": int(config.tp_size),
                            "master_weights_files": master_files,
                            "best_reward_mean": best_reward_mean,
                            "best_step": best_step,
                            "total_rollouts": total_rollouts,
                            "zero_variance_steps": zero_variance_steps,
                            "reward_timeouts": scorer.timeouts,
                            "rng_state": {
                                "iteration_seed": iter_seed,
                                "next_step": step + 1,
                            },
                            "config": {
                                "model": config.model,
                                "param_space": config.param_space,
                                "population_size": config.population_size,
                                "sigma": config.sigma,
                                "alpha": config.alpha,
                                "antithetic": config.antithetic,
                                "noise_mode": config.noise_mode,
                                "master_weights": config.master_weights,
                                "reward_shaping": config.reward_shaping,
                                "n_samples": n_samples,
                            },
                        },
                    )
                    if is_new_best:
                        best_ckpt_dir = ckpt_dir
                    _rotate_checkpoints(
                        ckpt_root,
                        limit=config.save_total_limit,
                        keep_dir=best_ckpt_dir if config.select_best else None,
                    )

                # Telemetry row (Actuator 12-key frozen contract + ES fields)
                now = time.monotonic()
                time_left.update(step, now)
                elapsed_s = round(now - started_mono, 3)
                step_s = max(1e-6, now - step_t0)
                est_tokens = math.fsum(gen_lengths) / 4.0
                tps = round(est_tokens / step_s, 1) if est_tokens > 0 else None
                epoch_val = round(data_cursor / len(rows), 4)
                eta_s = time_left.eta(step, config.steps, now)
                mem_gib = _track_vram(pool.memory_gib())

                extra: dict[str, Any] = {
                    "reward_mean": round(r_mean, 6),
                    "reward_std": round(r_std, 6),
                    "reward_min": round(r_min, 6),
                    "reward_max": round(r_max, 6),
                    "gen_len_mean": round(gen_len_mean, 2),
                    "zero_var_skipped": 1 if zero_var_skipped else 0,
                    "zero_variance_steps": zero_variance_steps,
                    "total_rollouts": total_rollouts,
                    "reward_timeouts": scorer.timeouts,
                    "valid_candidates": len(valid_tasks),
                }
                if eval_reward is not None:
                    extra["eval_reward"] = round(eval_reward, 6)

                row_payload: dict[str, Any] = {
                    # 12 frozen Actuator ProgressCallback keys
                    "step": step,
                    "max_steps": config.steps,
                    "epoch": epoch_val,
                    "loss": None,
                    "learning_rate": _finite(config.alpha),
                    "grad_norm": None,
                    "tokens_per_second": tps,
                    "elapsed_s": elapsed_s,
                    "eta_s": eta_s,
                    "memory_gib": mem_gib,
                    "eval_loss": None,
                    "reward": round(r_mean, 6),
                    "extra": extra,
                    # Direct ES convenience keys
                    "reward_mean": round(r_mean, 6),
                    "reward_std": round(r_std, 6),
                    "reward_min": round(r_min, 6),
                    "reward_max": round(r_max, 6),
                    "gen_len_mean": round(gen_len_mean, 2),
                    "zero_var_skipped": bool(zero_var_skipped),
                    "zero_variance_steps": int(zero_variance_steps),
                    "total_rollouts": total_rollouts,
                }
                if eval_reward is not None:
                    row_payload["eval_reward"] = round(eval_reward, 6)

                history.append(row_payload)
                _append_jsonl(metrics_path, row_payload)
                _atomic_write_json(
                    progress_path,
                    {
                        **row_payload,
                        "status": "running",
                        "backend": backend,
                        "rollout_backend": backend,
                        "param_space": config.param_space,
                        "master_weights": config.master_weights,
                        "best_reward_mean": _finite(best_reward_mean),
                        "best_step": best_step,
                    },
                )
                if progress_callback is not None:
                    progress_callback(row_payload)

            # Final held-out eval if not just evaluated on the last step.
            if eval_row_list and (
                config.eval_every <= 0
                or steps_completed == 0
                or steps_completed % config.eval_every != 0
            ):
                final_eval_reward = _eval_heldout(splitmix64(config.seed, 99_999_999))

            # Save final model (or restore best checkpoint when select_best=True).
            # Never leak rolling checkpoint state or es_master_weights* into final output_dir!
            if (
                config.select_best
                and best_ckpt_dir is not None
                and best_ckpt_dir.is_dir()
                and best_step != steps_completed
            ):
                output_dir.mkdir(parents=True, exist_ok=True)
                for item in best_ckpt_dir.iterdir():
                    if item.name == _STATE_FILE or item.name.startswith(_MASTER_WEIGHT_PREFIX):
                        continue
                    dest = output_dir / item.name
                    if dest.exists():
                        if dest.is_dir():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    if item.is_dir():
                        shutil.copytree(item, dest)
                    else:
                        shutil.copy2(item, dest)
            else:
                _atomic_save_model(pool, output_dir)

            final_mem = _track_vram(pool.memory_gib())
            total_elapsed = round(time.monotonic() - started_mono, 3)
            _atomic_write_json(
                progress_path,
                {
                    "step": steps_completed,
                    "max_steps": config.steps,
                    "epoch": round(data_cursor / len(rows), 4),
                    "loss": None,
                    "learning_rate": _finite(config.alpha),
                    "grad_norm": None,
                    "tokens_per_second": history[-1]["tokens_per_second"] if history else None,
                    "elapsed_s": total_elapsed,
                    "eta_s": 0.0,
                    "memory_gib": final_mem,
                    "eval_loss": None,
                    "reward": _finite(final_reward_mean),
                    "zero_var_skipped": bool(last_zero_var_skipped),
                    "zero_variance_steps": int(zero_variance_steps),
                    "extra": {
                        "zero_var_skipped": 1 if last_zero_var_skipped else 0,
                        "zero_variance_steps": zero_variance_steps,
                        "total_rollouts": total_rollouts,
                        "reward_timeouts": scorer.timeouts,
                        **(
                            {"eval_reward": round(final_eval_reward, 6)}
                            if final_eval_reward is not None
                            else {}
                        ),
                    },
                    "status": "stopped" if stopped_early else "completed",
                    "stop_reason": stop_reason,
                    "backend": backend,
                    "rollout_backend": backend,
                    "param_space": config.param_space,
                    "master_weights": config.master_weights,
                    "best_reward_mean": _finite(best_reward_mean),
                    "best_step": best_step,
                    "initial_eval_reward": _finite(initial_eval_reward),
                    "final_eval_reward": _finite(final_eval_reward),
                },
            )
    finally:
        scorer.close()
        if installed_signals:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    elapsed_seconds = round(time.monotonic() - started_mono, 3)
    metrics_dict: dict[str, Any] = {
        "zero_variance_steps": zero_variance_steps,
        "reward_timeouts": scorer.timeouts,
        "total_rollouts": total_rollouts,
    }
    if final_reward_mean is not None:
        metrics_dict["final_reward_mean"] = final_reward_mean
    if best_reward_mean is not None:
        metrics_dict["best_reward_mean"] = best_reward_mean
    if initial_eval_reward is not None:
        metrics_dict["initial_eval_reward"] = initial_eval_reward
    if final_eval_reward is not None:
        metrics_dict["final_eval_reward"] = final_eval_reward

    training_summary: dict[str, Any] = {
        "method": "es",
        "steps": steps_completed,
        "steps_completed": steps_completed,
        "max_steps": config.steps,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "rollout_backend": backend,
        "param_space": config.param_space,
        "master_weights": config.master_weights,
        "population_size": config.population_size,
        "sigma": config.sigma,
        "alpha": config.alpha,
        "antithetic": config.antithetic,
        "noise_mode": config.noise_mode,
        "reward_shaping": config.reward_shaping,
        "batch_size": config.batch_size,
        "n_samples": config.n_samples,
        "num_workers": config.num_workers,
        "tp_size": config.tp_size,
        "best_step": best_step,
        "reward_timeouts": scorer.timeouts,
        "initial_eval_reward": initial_eval_reward,
        "final_eval_reward": final_eval_reward,
        "peak_vram_gib": peak_vram_gib,
        "elapsed_seconds": elapsed_seconds,
    }

    return ESRunResult(
        output_dir=output_dir,
        artifact_kind=artifact_kind,
        steps_completed=steps_completed,
        stopped_early=stopped_early,
        rollout_backend=backend,
        param_space=config.param_space,
        master_weights=config.master_weights,
        final_reward_mean=final_reward_mean,
        best_reward_mean=best_reward_mean,
        zero_variance_steps=zero_variance_steps,
        total_rollouts=total_rollouts,
        peak_vram_gib=peak_vram_gib,
        elapsed_seconds=elapsed_seconds,
        metrics=metrics_dict,
        training_summary=training_summary,
        stop_reason=stop_reason,
        best_step=best_step,
        initial_eval_reward=initial_eval_reward,
        final_eval_reward=final_eval_reward,
        reward_timeouts=scorer.timeouts,
        metrics_path=metrics_path,
        progress_path=progress_path,
        history=history,
    )


def _es_option(recipe: Any, key: str, default: Any = None) -> Any:
    """Read an ES setting defensively across ``recipe.es``, ``transform.es``, ``trainer_args``, ``engine_args``."""
    for container in (
        getattr(recipe, "es", None),
        getattr(getattr(recipe, "transform", None), "es", None),
    ):
        if container is None:
            continue
        if isinstance(container, Mapping) and key in container and container[key] is not None:
            return container[key]
        val = getattr(container, key, None)
        if val is not None:
            return val
    for mapping_name in ("trainer_args", "engine_args"):
        mapping = getattr(recipe, mapping_name, None)
        if isinstance(mapping, Mapping):
            if key in mapping and mapping[key] is not None:
                return mapping[key]
            prefixed = f"es_{key}"
            if prefixed in mapping and mapping[prefixed] is not None:
                return mapping[prefixed]
    return default


def _is_harbor_split_row(row: Mapping[str, Any]) -> bool:
    return ("task_index" in row or "task" in row) and "prompt" not in row and "task_dir" not in row


def _enrich_harbor_rows(
    rows: Sequence[Mapping[str, Any]],
    environment: Any,
) -> list[dict[str, Any]]:
    """Enrich Harbor split rows (``task_index``/``task``) via the adapter's tasks list."""
    row_list = [dict(r) for r in rows]
    if not row_list or environment is None:
        return row_list
    if not any(_is_harbor_split_row(r) for r in row_list):
        return row_list

    env_tasks = list(environment.tasks()) if hasattr(environment, "tasks") else []
    by_index: dict[int, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for idx, task in enumerate(env_tasks):
        enriched = _task_to_row_dict(task)
        t_idx = enriched.get("task_index")
        if isinstance(t_idx, int):
            by_index[t_idx] = enriched
        else:
            by_index.setdefault(idx, enriched)
        for name_key in (enriched.get("task"), enriched.get("task_id")):
            if isinstance(name_key, str) and name_key:
                by_name[name_key] = enriched

    out: list[dict[str, Any]] = []
    for row in row_list:
        if not _is_harbor_split_row(row):
            out.append(row)
            continue
        matched: dict[str, Any] | None = None
        if "task_index" in row and row["task_index"] is not None:
            matched = by_index.get(int(row["task_index"]))
        if matched is None and "task" in row and row["task"] is not None:
            matched = by_name.get(str(row["task"]))
        if matched is None:
            raise KeyError(
                f"Harbor split row {row!r} could not be matched to any task in environment "
                f"{getattr(environment, 'name', 'harbor')!r}"
            )
        merged = {**matched, **row}
        if not merged.get("prompt") and matched.get("prompt"):
            merged["prompt"] = matched["prompt"]
        if not merged.get("task_dir") and matched.get("task_dir"):
            merged["task_dir"] = matched["task_dir"]
        out.append(merged)
    return out


def run_es_recipe(
    recipe: Any,
    *,
    train_rows: Sequence[Mapping[str, Any]],
    run_dir: str | Path,
    output_dir: str | Path,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
) -> ESRunResult:
    """Bridge an Actuator :class:`ApplianceRecipe` to :func:`train_es`."""
    from actuator.recipes.schema import ESSection

    settings = getattr(recipe, "trainer_settings", None) or getattr(recipe, "training", None)
    lora = getattr(recipe, "lora", None)
    budget = getattr(recipe, "budget", None)
    transform = getattr(recipe, "transform", None)

    raw_es = getattr(transform, "es", None) if transform is not None else None
    es_cfg = raw_es if isinstance(raw_es, ESSection) else ESSection()

    param_space = str(
        _es_option(
            recipe,
            "param_space",
            es_cfg.param_space if raw_es is not None else ("lora" if lora is not None else "full"),
        )
    )
    batch_size = int(_es_option(recipe, "batch_size", es_cfg.batch_size))
    mini_batch_raw = _es_option(recipe, "mini_batch_size", es_cfg.mini_batch_size)
    mini_batch_size = int(mini_batch_raw) if mini_batch_raw is not None else None
    n_samples = int(_es_option(recipe, "n_samples", es_cfg.n_samples))

    steps = _es_option(recipe, "steps", None)
    if steps is None and budget is not None:
        if getattr(budget, "steps", None) is not None:
            steps = int(budget.steps)
        elif getattr(budget, "epochs", None) is not None:
            n_rows = max(1, len(train_rows))
            steps = max(1, math.ceil(int(budget.epochs) * n_rows / max(1, batch_size)))
    if steps is None:
        steps = 100

    # Always resolve alpha from ESSection.effective_alpha(); NEVER substitute training.learning_rate.
    explicit_alpha = _es_option(recipe, "alpha", None)
    sigma = float(_es_option(recipe, "sigma", es_cfg.sigma))
    if explicit_alpha is not None:
        alpha = float(explicit_alpha)
    elif raw_es is not None and isinstance(raw_es, ESSection):
        alpha = float(es_cfg.effective_alpha())
    else:
        alpha = float(ESSection(sigma=sigma).effective_alpha())

    device = getattr(settings, "device", None)

    # Resolve backend hint from es_cfg / trainer_settings.engine / trainer_settings.use_vllm.
    rollout_backend = _es_option(recipe, "rollout_backend", None)
    if rollout_backend is None or rollout_backend == "auto":
        engine = getattr(settings, "engine", None)
        use_vllm = getattr(settings, "use_vllm", None)
        if engine == "mlx":
            rollout_backend = "mlx"
        elif use_vllm is False:
            rollout_backend = "torch"
        elif use_vllm is True and param_space == "full" and device not in ("cpu", "mps"):
            rollout_backend = "vllm"
        else:
            rollout_backend = es_cfg.rollout_backend

    lora_targets: str | tuple[str, ...] = "all-linear"
    if lora is not None and getattr(lora, "targets", None) is not None:
        raw_targets = lora.targets
        lora_targets = (
            tuple(raw_targets) if isinstance(raw_targets, (list, tuple)) else str(raw_targets)
        )

    raw_stop = _es_option(recipe, "stop", ())
    stop_tuple = tuple(raw_stop) if isinstance(raw_stop, (list, tuple)) else ()

    resolved_dtype = (
        getattr(settings, "dtype", None)
        or _es_option(recipe, "dtype", None)
        or ("float32" if device == "cpu" else "bfloat16")
    )

    save_steps_val = _es_option(recipe, "save_steps", getattr(settings, "save_steps", None))
    save_total_limit_val = _es_option(
        recipe, "save_total_limit", getattr(settings, "save_total_limit", None)
    )
    select_best_val = _es_option(recipe, "select_best", getattr(settings, "select_best", False))
    resume_ckpt = _es_option(
        recipe, "resume_from_checkpoint", getattr(settings, "resume_from_checkpoint", None)
    )
    num_workers_val = _es_option(recipe, "num_workers", es_cfg.num_workers)

    config = ESRunConfig(
        model=str(recipe.model),
        tokenizer=getattr(recipe, "tokenizer", None),
        output_dir=Path(output_dir),
        run_dir=Path(run_dir),
        param_space=param_space,  # type: ignore[arg-type]
        quantization="nf4" if getattr(recipe, "quantization", None) == "nf4" else None,
        dtype=str(resolved_dtype),
        device=str(device) if device is not None else None,
        trust_remote_code=bool(
            getattr(recipe, "model_args", {}).get("trust_remote_code", False)
            if isinstance(getattr(recipe, "model_args", None), Mapping)
            else False
        ),
        chat_template=getattr(settings, "chat_template", None),
        enable_thinking=getattr(settings, "enable_thinking", False),
        steps=int(steps),
        population_size=int(_es_option(recipe, "population_size", es_cfg.population_size)),
        sigma=sigma,
        alpha=alpha,
        antithetic=bool(_es_option(recipe, "antithetic", es_cfg.antithetic)),
        noise_mode=str(_es_option(recipe, "noise_mode", es_cfg.noise_mode)),  # type: ignore[arg-type]
        master_weights=str(_es_option(recipe, "master_weights", es_cfg.master_weights)),  # type: ignore[arg-type]
        reward_shaping=str(_es_option(recipe, "reward_shaping", es_cfg.reward_shaping)),  # type: ignore[arg-type]
        seed=int(_es_option(recipe, "seed", getattr(getattr(recipe, "run", None), "seed", 42) or 42)),
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        max_new_tokens=int(_es_option(recipe, "max_new_tokens", es_cfg.max_new_tokens)),
        temperature=float(_es_option(recipe, "temperature", es_cfg.temperature)),
        top_p=float(_es_option(recipe, "top_p", es_cfg.top_p)),
        n_samples=n_samples,
        stop=stop_tuple,
        eval_batch_size=int(_es_option(recipe, "eval_batch_size", mini_batch_size or 16)),
        max_turns=int(_es_option(recipe, "max_turns", 6)),
        lora_r=int(getattr(lora, "r", 16) if lora is not None else _es_option(recipe, "lora_r", 16)),
        lora_alpha=int(
            getattr(lora, "alpha", 32) if lora is not None else _es_option(recipe, "lora_alpha", 32)
        ),
        lora_target_modules=lora_targets,
        rollout_backend=str(rollout_backend),  # type: ignore[arg-type]
        num_workers=int(num_workers_val) if num_workers_val is not None else 1,
        tp_size=int(_es_option(recipe, "tp_size", es_cfg.tp_size)),
        gpu_memory_utilization=float(
            _es_option(recipe, "gpu_memory_utilization", es_cfg.gpu_memory_utilization)
        ),
        max_model_len=_es_option(recipe, "max_model_len", None),
        enforce_eager=bool(_es_option(recipe, "enforce_eager", False)),
        reward_timeout_s=float(_es_option(recipe, "reward_timeout_s", es_cfg.reward_timeout_s)),
        eval_every=int(_es_option(recipe, "eval_every", es_cfg.eval_every)),
        save_steps=int(save_steps_val) if save_steps_val is not None else 0,
        save_total_limit=int(save_total_limit_val) if save_total_limit_val is not None else 2,
        resume_from_checkpoint=resume_ckpt,
        checksum_every=int(_es_option(recipe, "checksum_every", 10)),
        select_best=bool(select_best_val),
    )

    environment = None
    env_spec = getattr(transform, "environment", None) if transform is not None else None
    if env_spec:
        from actuator.adapters.trl.environments import resolve_environment

        resolved_env_spec = str(env_spec)
        if resolved_env_spec.startswith("harbor:") and getattr(transform, "dataset", None):
            with contextlib.suppress(Exception):
                from actuator.data.rows import split_parts
                from actuator.data.rows import validate as validate_rows

                parts = split_parts(str(transform.dataset))
                if parts is not None and "train" in parts:
                    read = validate_rows(parts["train"])
                    if getattr(read, "tasks", None):
                        resolved_env_spec = f"harbor:{read.tasks}"
        environment = resolve_environment(resolved_env_spec)

    resolved_train_rows: list[Mapping[str, Any]] = _enrich_harbor_rows(train_rows, environment)
    resolved_eval_rows: list[Mapping[str, Any]] | None = (
        _enrich_harbor_rows(eval_rows, environment) if eval_rows is not None else None
    )

    reward_fn = None
    reward_spec = getattr(transform, "reward", None) if transform is not None else None
    if reward_spec:
        from actuator.probes.reward import reward_functions

        funcs, weights = reward_functions(str(reward_spec), resolved_train_rows, training=True)
        reward_fn = _combine_weighted_rewards(funcs, weights)

    system_prompt = getattr(transform, "system_prompt", None) if transform is not None else None

    return train_es(
        config,
        train_rows=resolved_train_rows,
        reward_fn=reward_fn,
        reward_spec=str(reward_spec) if reward_spec else None,
        environment=environment,
        eval_rows=resolved_eval_rows,
        system_prompt=system_prompt,
    )
