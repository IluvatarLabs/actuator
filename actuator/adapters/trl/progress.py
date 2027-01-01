"""Live TRL progress JSONL writer, completions/shortcuts callbacks, and stop-file watcher."""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

from actuator.adapters._time_left import TimeLeft
from actuator.audit.evidence import finite as _finite
from actuator.recipes.pipeline.types import PHASES_FILE

logger = logging.getLogger(__name__)
GIB = 1024**3
COMPLETIONS_FILE = "completions.jsonl"
STOP_FILE = "stop"
EXTRA = "The spend limit stops training; scoring and saving the model after that cost extra."
STOP_POLL_SECONDS = 1.0
_ROW_KEYS = frozenset({"loss", "learning_rate", "grad_norm", "eval_loss", "reward", "epoch"})


class _Appender:
    """Async single-writer queue for JSONL logs."""

    def __init__(self) -> None:
        self.pieces: queue.Queue[tuple[Path, str]] = queue.Queue()
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None

    def put(self, path: Path, text: str) -> None:
        self.check()
        if self.thread is None:
            self.thread = threading.Thread(target=self._write, name="progress", daemon=True)
            self.thread.start()
        self.pieces.put((path, text))

    def flush(self) -> None:
        self.pieces.join()

    def check(self) -> None:
        err = self.error
        if err is not None:
            self.error = None
            raise err

    def _write(self) -> None:
        while True:
            path, text = self.pieces.get()
            try:
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(text)
            except Exception as error:
                self.error = self.error or error
            finally:
                self.pieces.task_done()


ROWS = _Appender()


class RowsCallback(TrainerCallback):
    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        ROWS.flush()
        ROWS.check()


class ProgressCallback(RowsCallback):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.started: float | None = None
        self.counted: tuple[float, float] | None = None
        self.mps_peak = 0
        self.time_left: TimeLeft | None = None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.started = time.monotonic()
        self.time_left = TimeLeft(state.global_step)

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        if state.is_world_process_zero and self.time_left is not None:
            self.time_left.update(state.global_step)

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
        if not state.is_world_process_zero:
            return
        logs = logs or {}
        now = time.monotonic()
        step = state.global_step
        total = state.max_steps
        row = {
            "step": step,
            "max_steps": total or None,
            "epoch": _finite(state.epoch),
            **{
                k: _finite(logs.get(k))
                for k in ("loss", "learning_rate", "grad_norm", "eval_loss", "reward")
            },
            "tokens_per_second": self._rate(logs.get("num_tokens"), now),
            "elapsed_s": round(now - (now if self.started is None else self.started), 3),
            "eta_s": None if self.time_left is None else self.time_left.eta(step, total),
            "memory_gib": self._memory(args.device),
            "extra": {k: _finite(v) for k, v in logs.items() if k not in _ROW_KEYS and _numeric(v)},
        }
        ROWS.put(self.path, json.dumps(row) + "\n")

    def _rate(self, tokens: Any, now: float) -> float | None:
        if _finite(tokens) is None or self.started is None:
            return None
        before, then = self.counted or (0.0, self.started)
        self.counted = (float(tokens), now)
        secs = now - then
        return round((tokens - before) / secs, 1) if secs > 0 and tokens >= before else None

    def _memory(self, device: Any) -> float | None:
        if device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(device) / GIB, 2)
        if device.type == "mps":
            self.mps_peak = max(self.mps_peak, torch.mps.driver_allocated_memory())
            return round(self.mps_peak / GIB, 2)
        return None


class CompletionsCallback(RowsCallback):
    def __init__(self, trainer: Any, path: str | Path) -> None:
        self.trainer = trainer
        self.path = Path(path)
        self.written: int | None = None

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
        buf = getattr(self.trainer, "_logs", None)
        if (
            not state.is_world_process_zero
            or state.global_step == self.written
            or not isinstance(buf, dict)
            or not buf.get("completion")
        ):
            return
        self.written = state.global_step
        rewards = {n: list(s) for n, s in dict(buf.get("rewards", {})).items()}
        adv = list(buf.get("advantages") or ())
        extra = {n: list(v) for n, v in dict(buf.get("extra", {})).items()}
        lines = []
        for i, (p, c) in enumerate(zip(buf["prompt"], buf["completion"])):
            rec: dict[str, Any] = {
                "step": state.global_step,
                "prompt": p,
                "completion": c,
                "rewards": {n: _finite(_at(s, i)) for n, s in rewards.items()},
                "advantage": _finite(_at(adv, i)),
            }
            if extra:
                rec["extra"] = {n: _at(v, i) for n, v in extra.items()}
            lines.append(json.dumps(rec, default=str) + "\n")
        ROWS.put(self.path, "".join(lines))


class ShortcutsCallback(TrainerCallback):
    def __init__(self, trainer: Any) -> None:
        from actuator.probes.integrity import OnlineShortcutMonitor

        self.trainer = trainer
        self.monitor = trainer.actuator_shortcuts = OnlineShortcutMonitor()
        self.seen: tuple[int, ...] = ()

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        buf = getattr(self.trainer, "_logs", None)
        if (
            not state.is_world_process_zero
            or not isinstance(buf, dict)
            or not buf.get("completion")
        ):
            return
        comps = list(buf["completion"])
        batch = tuple(map(id, comps))
        if batch == self.seen:
            return
        self.seen = batch
        scores = dict(buf.get("rewards", {}))
        names = list(getattr(self.trainer, "reward_func_names", None) or scores)
        w_raw = getattr(self.trainer, "reward_weights", None)
        ws = [float(w) for w in w_raw.tolist()] if w_raw is not None else [1.0] * len(names)
        cols = [(list(scores.get(n) or ()), w) for n, w in zip(names, ws)]
        rewards = []
        for i in range(len(comps)):
            weighted = []
            for column, weight in cols:
                value = _finite(_at(column, i))
                if value is not None:
                    weighted.append((value, weight))
            rewards.append(sum(v * w for v, w in weighted) if weighted else None)
        for alert in self.monitor.observe(rewards, step=state.global_step, completions=comps):
            print(alert.line(), flush=True)


class StopFileCallback(TrainerCallback):
    def __init__(self, path: str | Path | None, accelerator: Any) -> None:
        self.path = None if path is None else Path(path)
        self.accelerator = accelerator
        self.stopped_at: int | None = None
        self.asked = threading.Event()
        self.ended = threading.Event()
        self.watcher: threading.Thread | None = None
        self.failed: OSError | None = None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        if self.path is not None and (self.watcher is None or not self.watcher.is_alive()):
            self.ended.clear()
            self.watcher = threading.Thread(target=self._watch, name="stop-file", daemon=True)
            self.watcher.start()

    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.ended.set()

    def _watch(self) -> None:
        try:
            while not self.path.exists():
                if self.ended.wait(STOP_POLL_SECONDS):
                    return
        except OSError as error:
            self.failed = error
        self.asked.set()

    def ends_now(self, step: int) -> str | None:
        """Why a step that still waits for its data should not wait on."""
        if not self.asked.is_set():
            return None
        self.stopped_at = step
        return "The run was asked to stop."

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.failed is not None:
            raise self.failed
        if _on_any_process(self.accelerator, self.asked.is_set()):
            control.should_training_stop = True
            self.stopped_at = int(state.global_step)
        return control


_NON_FINITE_ROLLBACK_REASONS = frozenset(
    {"repeated_non_finite_gradients", "repeated_non_finite_loss"}
)


class FiniteLossCallback(TrainerCallback):
    """Stops training on NaN/Inf loss or non-finite weights so a diverged run exports nothing.

    When ``control.safety.interlock`` actually neutralizes a step's non-finite gradients, that
    step is skipped and counted by :class:`SafetyGuard`. Any un-neutralized non-finite loss,
    halting non-finite rollback, or non-finite parameter at training end blocks export.
    """

    def __init__(self, accelerator: Any, *, safety_guard: Any = None) -> None:
        self.accelerator = accelerator
        self.safety_guard = safety_guard
        self.diverged: tuple[int, float] | None = None
        self._rollback_reason: str | None = None
        self._bad_weights: list[str] = []

    def attach_safety_guard(self, guard: Any) -> None:
        self.safety_guard = guard

    def _step_was_neutralized(self, state: Any) -> bool:
        guard = self.safety_guard
        if guard is None or not getattr(getattr(guard, "interlock", None), "armed", False):
            return False
        ns = getattr(guard, "_neutralized_step", None)
        if ns is None:
            return False
        step = int(getattr(state, "global_step", 0))
        return step in (ns, ns + 1)

    def _check_guard_rollback(self) -> bool:
        guard = self.safety_guard
        req = getattr(guard, "rollback_request", None) if guard is not None else None
        if req is None or req.reason not in _NON_FINITE_ROLLBACK_REASONS:
            return False
        cfg = getattr(guard, "config", None)
        halt = True if cfg is None else bool(getattr(cfg, "halt_on_rollback", True))
        interlock = getattr(guard, "interlock", None)
        all_prevented = interlock is not None and interlock.breaching_update_applied is False
        if not halt and all_prevented:
            return False
        if self.diverged is None:
            self.diverged = (int(req.step), math.nan)
            self._rollback_reason = req.reason
        return True

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> Any:
        if self._check_guard_rollback():
            if self.accelerator is None or self.accelerator.num_processes == 1:
                control.should_training_stop = True
            return control
        if self.diverged is None and isinstance(logs, dict):
            keys = ("train_loss",) if self._step_was_neutralized(state) else ("loss", "train_loss")
            for key in keys:
                raw = logs.get(key)
                if _numeric(raw) and not math.isfinite(raw):
                    self.diverged = (int(state.global_step), float(raw))
                    if self.accelerator is None or self.accelerator.num_processes == 1:
                        control.should_training_stop = True
                    break
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        self._check_guard_rollback()
        asked = self.diverged is not None
        if self.accelerator is not None:
            asked = _on_any_process(self.accelerator, asked)
        if asked:
            control.should_training_stop = True
        return control

    def on_train_end(
        self, args: Any, state: Any, control: Any, model: Any = None, **kw: Any
    ) -> Any:
        if self.diverged is None and model is not None:
            from actuator.control.safety import non_finite_parameters

            bad = non_finite_parameters(model)
            if bad:
                self.diverged = (int(getattr(state, "global_step", 0)), math.nan)
                self._bad_weights = bad
        return control

    def failure_message(self) -> str | None:
        self._check_guard_rollback()
        asked = self.diverged is not None
        if self.accelerator is not None:
            asked = _on_any_process(self.accelerator, asked)
        if not asked:
            return None
        if self._bad_weights:
            names = ", ".join(self._bad_weights)
            return f"Training diverged (non-finite weights in {names}); stopped without exporting."
        if self.diverged is not None:
            step, value = self.diverged
            if self._rollback_reason is not None:
                reason = self._rollback_reason.replace("non_finite", "non-finite").replace("_", " ")
                return f"Training diverged ({reason} at step {step}); stopped without exporting."
            return f"Training diverged (non-finite loss {value!r} at step {step}); stopped without exporting."
        return "Training diverged (non-finite loss); stopped without exporting."


class RouterConfigCallback(TrainerCallback):
    """Puts back what TRL changes in an expert model's config to read its router."""

    def __init__(self, model: Any) -> None:
        self.config = model.config.get_text_config()
        names = ("output_router_logits", "router_aux_loss_coef")
        self.loaded = {n: getattr(self.config, n) for n in names if hasattr(self.config, n)}

    def settle(self) -> None:
        """Keep router outputs off after the trainer is built, unless the model loaded with them."""
        if "output_router_logits" in self.loaded and not self.loaded["output_router_logits"]:
            self.config.output_router_logits = False

    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        for name, value in self.loaded.items():
            setattr(self.config, name, value)


def run_began(run_dir: Path) -> float:
    """When the run's first phase started, by ``time.time``."""
    phases = run_dir / PHASES_FILE
    first = phases.read_text(encoding="utf-8").partition("\n")[0] if phases.is_file() else ""
    return datetime.fromisoformat(json.loads(first)["at"]).timestamp() if first else time.time()


class SpendLimitCallback(TrainerCallback):
    """Charges the run's GPU time to its ledger, and stops before a step it cannot pay for.

    Time counts from ``began``, so loading and scoring the original model come out of the limit.
    """

    def __init__(self, ledger: Any, accelerator: Any, began: float) -> None:
        self.ledger = ledger
        self.accelerator = accelerator
        self.charged_to = time.monotonic() - (time.time() - began)
        self.step_cost = 0.0

    def _charge(self) -> float:
        """What the time since the last charge cost, over all of the run's GPUs."""
        now = time.monotonic()
        seconds = (now - self.charged_to) * self.accelerator.num_processes
        self.charged_to = now
        return self.ledger.record_gpu_seconds(seconds, raise_on_exceed=False)

    def _spent(self, ahead: float) -> bool:
        """Whether the limit does not pay for ``ahead`` more dollars; the first time it says so."""
        paid = self.ledger.total_usd
        limit = self.ledger.max_cost_usd
        if not self.ledger.stopped_budget and limit - paid > ahead:
            return False
        self.ledger.mark_stopped_budget()
        logger.warning("Training stops here: $%.4f is spent of $%.4f. %s", paid, limit, EXTRA)
        return True

    def ends_now(self, step: int) -> str | None:
        """Why a step that still waits for its data should not wait on."""
        self._charge()
        return "The spend limit is reached." if self._spent(0.0) else None

    def _stop_if_spent(self, control: Any) -> None:
        asks = self.accelerator.is_main_process and not control.should_training_stop
        if _on_any_process(self.accelerator, asks and self._spent(self.step_cost)):
            control.should_training_stop = True

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        if self.accelerator.is_main_process:
            self._charge()
        self._stop_if_spent(control)

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        if self.accelerator.is_main_process:
            self.step_cost = self._charge()
        self._stop_if_spent(control)

    def on_log(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        if self.accelerator.num_processes == 1:  # evaluation and saving take time too
            self._charge()
            self._stop_if_spent(control)


def _on_any_process(accelerator: Any, asked: bool) -> bool:
    if accelerator.num_processes > 1:
        if asked:
            accelerator.set_trigger()
        asked = accelerator.check_trigger()
    return asked


def _at(values: list[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
