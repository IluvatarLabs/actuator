"""Live progress for the TRL engine: one JSON row per log event in ``<run>/metrics.jsonl``, TRL's
sampled completions in ``<run>/completions.jsonl``, and the stop file ``<run>/stop``.

A transformers ``TrainerCallback`` whose ``on_log`` appends one row, the way LLaMA-Factory's
``LogCallback`` writes ``trainer_log.jsonl``: the CLI's progress line (``cli/live.py``) and the
web app's chart tail the file, so neither needs the trainer's process. The twelve keys are a
frozen interface; every other number the log event carries rides in ``extra``, so GRPO's
``reward_std``, ``frac_reward_zero_std``, KL, entropy, lengths and clip ratios reach the live
view. The mlx engine writes the same rows. A
value the event does not carry is ``null``, and so is a non-finite one: a reader parsing strict
JSON (a browser) refuses ``NaN``. Only the main process writes (``state.is_world_process_zero``),
so a multi-process run writes one row per event.

The training thread does no file I/O in the run folder: on a network folder one ``stat`` can take
over a second. Rows go to a queue that one thread of their own writes, in order, as TensorBoard's
event writer does (2.21.0 ``tensorboard/summary/writer/event_file_writer.py:137-292``, its
``_AsyncWriter``), and the stop file is looked for by a thread of its own
(:class:`StopFileCallback`).
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

__all__ = [
    "COMPLETIONS_FILE",
    "ROWS",
    "STOP_FILE",
    "CompletionsCallback",
    "ProgressCallback",
    "RowsCallback",
    "StopFileCallback",
    "TimeLeft",
]

GIB = 1024**3

COMPLETIONS_FILE = "completions.jsonl"
"""TRL's sampled completions with their rewards, one JSON row per completion."""

STOP_FILE = "stop"
"""The file ``actuator stop RUN`` writes in the run directory: the run stops at the end of the first
optimizer step that ends once the file has been seen (:data:`STOP_POLL_SECONDS`), and keeps the
model it has."""

STOP_POLL_SECONDS = 1.0
"""How often the stop file is looked for: the interval of watchdog's polling observer (7.1.1
``observers/api.py:22-23``). It is seen at most this long after it appears, plus the time two looks
at the run folder take (the look under way when it appeared may miss it): about a second on a local
disk."""


class _Appender:
    """Appends text to files from one thread of its own, in the order it is given, each piece with
    one write: TensorBoard's ``_AsyncWriter`` and ``_AsyncWriterThread`` (``:137-292``), a queue and
    a daemon thread, and the thread's failure raised in the caller at its next call (``:206-212``).
    Unlike TensorBoard's, each piece is written and closed as it arrives, since the app and the
    run's terminal (``cli/live.ProgressView``) read the files live. :meth:`flush` waits until every
    piece given is written:
    at the end of training, and wherever training ends otherwise (``appliance.discard_scratch``),
    before Ctrl-C and SIGTERM end the process without exit handlers
    (``cli/_main._end_by_ctrl_c``, ``cli/launch.stops_on_sigterm``)."""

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
        """Wait until every piece given is written; the first failure is raised by :meth:`check`."""
        self.pieces.join()

    def check(self) -> None:
        if self.error is not None:
            error, self.error = self.error, None
            raise error

    def _write(self) -> None:
        while True:
            path, text = self.pieces.get()
            try:
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(text)
            except Exception as error:  # noqa: BLE001 - raised in the caller, as TensorBoard does
                self.error = self.error or error
            finally:
                self.pieces.task_done()


ROWS = _Appender()
"""The one writer of ``metrics.jsonl``, ``completions.jsonl`` and ``probe-scores.jsonl``
(``appliance.probe_score_callback``) in this process."""


class RowsCallback(TrainerCallback):
    """A callback whose rows go through :data:`ROWS`: at the end of training it waits until they
    are written, and raises a failure to write them."""

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        ROWS.flush()
        ROWS.check()


_ROW_KEYS = frozenset({"loss", "learning_rate", "grad_norm", "eval_loss", "reward", "epoch"})
"""The log keys a row's own fields already carry, as logged; every other number goes to ``extra``.
``num_tokens`` stays in ``extra`` too: the row carries its rate, not the running total."""


SMOOTHING = 0.3
"""tqdm's default ``smoothing`` (4.70.1 ``std.py:963``), the weight of the latest sample in its
moving averages of the steps and the seconds between two samples."""

MININTERVAL = 0.1
"""tqdm's default ``mininterval`` (``std.py:961``): steps that end within this many seconds of the
last sample are taken together in the next one."""


class _EMA:
    """tqdm's ``EMA`` (``std.py:211-237``): an exponential moving average whose early values are
    corrected for its start at zero, so its first value is its first sample."""

    def __init__(self) -> None:
        self.last = 0.0
        self.calls = 0

    def __call__(self, value: float | None = None) -> float:
        beta = 1 - SMOOTHING
        if value is not None:
            self.last = SMOOTHING * value + beta * self.last
            self.calls += 1
        return self.last / (1 - beta**self.calls) if self.calls else self.last


class TimeLeft:
    """The time left of a run, as tqdm estimates it (transformers' own progress bar,
    ``trainer_callback.ProgressCallback``, is ``tqdm(total=max_steps)`` updated at each step's
    end): the steps left over tqdm's smoothed rate, the moving average of the steps between two
    samples over that of the seconds between them (``std.py:1237-1247``, ``:1466``, ``:573``), so
    the slow first steps of a run or a resume weigh less with each step after them. Before its
    first sample it is the steps done over the time taken (``:550-551``). Steps count from
    ``step``, the step the process began at, tqdm's ``initial``: a resumed run's earlier steps
    took none of its time. One :meth:`update` may bring any number of steps, as tqdm's
    ``update(n)`` does. Times are ``time.monotonic()`` seconds."""

    def __init__(self, step: int, now: float) -> None:
        self.first_step, self.started = step, now
        self.sampled = (step, now)  # (step, time) at the last sample
        self.steps, self.seconds = _EMA(), _EMA()

    def update(self, step: int, now: float) -> None:
        """tqdm's ``update`` (``std.py:1237-1247``, ``:1266-1267``): a sample once
        :data:`MININTERVAL` has passed since the last one and a step has been done."""
        last, then = self.sampled
        steps, seconds = step - last, now - then
        if seconds >= MININTERVAL and steps > 0:
            self.steps(steps)
            self.seconds(seconds)
            self.sampled = (step, now)

    def eta(self, step: int, total: int | None, now: float) -> float | None:
        """The seconds left at ``step`` of ``total``; ``None`` before any step was done, or with
        no total."""
        if self.seconds():
            rate = self.steps() / self.seconds()  # tqdm's smoothed rate (std.py:1466)
        else:
            done, elapsed = step - self.first_step, now - self.started
            rate = done / elapsed if done > 0 and elapsed > 0 else 0.0  # (:550-551)
        return round((total - step) / rate, 3) if rate > 0 and total else None  # (:573)


class ProgressCallback(RowsCallback):
    """Appends one row to ``path`` per log event (``logging_steps``, each evaluation, the end).

    ``tokens_per_second`` is TRL's own count, ``num_tokens`` in the logged metrics (every
    token the step processed, gathered over the processes: TRL 1.14.2 ``sft_trainer.py:1905``,
    ``dpo_trainer.py:1659``, ``kto_trainer.py:1641``, ``grpo_trainer.py:2356``), over the time
    since the last row that carried one. ``memory_gib`` is the device's peak allocated memory
    on CUDA (``torch.cuda.max_memory_allocated``); torch 2.13 keeps no peak on MPS, so there it
    is the largest ``torch.mps.driver_allocated_memory`` seen at a log event, the process's whole
    Metal footprint; ``null`` on the CPU. ``extra`` holds every other numeric key the event
    passes (TRL's metrics, transformers' end-of-run totals), each a finite number or ``null``.

    ``eta_s``, the time left, is :class:`TimeLeft`'s, sampled at each step's end."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.started: float | None = None
        self.counted: tuple[float, float] | None = None  # (tokens, time) at the last count
        self.mps_peak = 0
        self.time_left: TimeLeft | None = None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.started = time.monotonic()
        # A resumed run's state is its checkpoint's by now, step included (transformers 5.15.1
        # ``trainer.py:1568``, called at ``:1485``, before ``on_train_begin`` at ``:1524``); a
        # fresh run's step is 0.
        self.time_left = TimeLeft(state.global_step, self.started)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.is_world_process_zero and self.time_left is not None:
            self.time_left.update(state.global_step, time.monotonic())

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if not state.is_world_process_zero:
            return
        logs = logs or {}
        now = time.monotonic()
        elapsed = now - (now if self.started is None else self.started)
        step, total = state.global_step, state.max_steps
        row = {
            "step": step,
            "max_steps": total or None,
            "epoch": _finite(state.epoch),
            "loss": _finite(logs.get("loss")),
            "learning_rate": _finite(logs.get("learning_rate")),
            "grad_norm": _finite(logs.get("grad_norm")),
            "tokens_per_second": self._rate(logs.get("num_tokens"), now),
            "elapsed_s": round(elapsed, 3),
            "eta_s": None if self.time_left is None else self.time_left.eta(step, total, now),
            "memory_gib": self._memory(args.device),
            "eval_loss": _finite(logs.get("eval_loss")),
            "reward": _finite(logs.get("reward")),
            "extra": {
                key: _finite(value)
                for key, value in logs.items()
                if key not in _ROW_KEYS and _numeric(value)
            },
        }
        ROWS.put(self.path, json.dumps(row) + "\n")  # one write: the row lands whole

    def _rate(self, tokens: Any, now: float) -> float | None:
        if _finite(tokens) is None or self.started is None:
            return None
        before, then = self.counted or (0.0, self.started)
        self.counted = (float(tokens), now)
        seconds = now - then
        return round((tokens - before) / seconds, 1) if seconds > 0 and tokens >= before else None

    def _memory(self, device: Any) -> float | None:
        if device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(device) / GIB, 2)
        if device.type == "mps":
            self.mps_peak = max(self.mps_peak, torch.mps.driver_allocated_memory())
            return round(self.mps_peak / GIB, 2)
        return None


class CompletionsCallback(RowsCallback):
    """Appends TRL's sampled completions to ``path``, one row per completion, at each log event
    that follows new training steps.

    The rows are the ones TRL's own completions table is built from (``log_completions``,
    TRL 1.14.2 ``grpo_trainer.py:3409-3418``): the trainer's buffer of the latest generation
    batch, which GRPO fills on every step whether or not ``log_completions`` is on
    (``:1061-1068``, ``:2899-2910``), gathered over the processes. Read here rather than through
    ``log_completions``, which prints every sample to the console (``:3394-3404``) that the
    appliance keeps quiet. Each row: ``step``, ``prompt``, ``completion``, ``rewards`` (each
    reward function's score by TRL's name for it, ``null`` where it gave none), ``advantage``,
    and ``extra`` where a reward function logged columns of its own. A trainer with no such
    buffer, or an empty one (the distillation trainer fills it only under ``log_completions``),
    writes nothing. Only the main process writes."""

    def __init__(self, trainer: Any, path: str | Path) -> None:
        self.trainer = trainer
        self.path = Path(path)
        self.written: int | None = None  # the step whose batch was written last

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if not state.is_world_process_zero or state.global_step == self.written:
            return  # an evaluation's or the end's row repeats the step's batch
        buffer = getattr(self.trainer, "_logs", None)
        if not isinstance(buffer, dict) or not buffer.get("completion"):
            return
        self.written = state.global_step
        rewards = {name: list(scores) for name, scores in dict(buffer.get("rewards", {})).items()}
        advantages = list(buffer.get("advantages") or ())
        extra = {name: list(values) for name, values in dict(buffer.get("extra", {})).items()}
        lines = []
        for i, (prompt, completion) in enumerate(zip(buffer["prompt"], buffer["completion"])):
            row: dict[str, Any] = {
                "step": state.global_step,
                "prompt": prompt,
                "completion": completion,
                "rewards": {name: _finite(_at(scores, i)) for name, scores in rewards.items()},
                "advantage": _finite(_at(advantages, i)),
            }
            if extra:
                row["extra"] = {name: _at(values, i) for name, values in extra.items()}
            # `default=str`: a reward function's own logged column may hold any object.
            lines.append(json.dumps(row, default=str) + "\n")
        ROWS.put(self.path, "".join(lines))


class StopFileCallback(TrainerCallback):
    """Stops training at the end of the first optimizer step that ends once ``path`` has been seen,
    and keeps the model:
    ``TrainerControl.should_training_stop``, the flag transformers' own early stopping sets
    (``trainer_callback.py:769-770``), so ``train()`` returns as at its last step, loads the best
    checkpoint where ``training.select_best`` asks, and the run goes on to its judged export.

    Several processes stop on one step together: the writer, the one process that knows the run
    directory, raises accelerate's trigger, and every process reads it
    (``Accelerator.set_trigger`` and ``check_trigger``, accelerate 1.14.0
    ``accelerator.py:2852-2909``, a reduction across the processes), so no process waits on a
    peer that stopped. ``stopped_at`` is the step it stopped at, for the receipt.

    The file is looked for every :data:`STOP_POLL_SECONDS` by a thread of its own, which sets a
    ``threading.Event`` the step's end reads, so the training thread never waits on the folder."""

    def __init__(self, path: str | Path | None, accelerator: Any) -> None:
        self.path = None if path is None else Path(path)
        self.accelerator = accelerator
        self.stopped_at: int | None = None
        self.asked, self.ended = threading.Event(), threading.Event()
        self.watcher: threading.Thread | None = None
        self.failed: OSError | None = None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.path is not None and (self.watcher is None or not self.watcher.is_alive()):
            self.ended.clear()
            self.watcher = threading.Thread(target=self._watch, name="stop-file", daemon=True)
            self.watcher.start()

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.ended.set()

    def _watch(self) -> None:
        try:
            while not self.path.exists():
                if self.ended.wait(STOP_POLL_SECONDS):
                    return
        except OSError as error:  # a folder that cannot be read: raised at the step's end
            self.failed = error
        self.asked.set()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        asked = self.asked.is_set()
        if self.failed is not None:
            raise self.failed
        if self.accelerator.num_processes > 1:
            if asked:
                self.accelerator.set_trigger()
            asked = self.accelerator.check_trigger()
        if asked:
            control.should_training_stop = True
            self.stopped_at = int(state.global_step)
        return control


def _at(values: list[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value: Any) -> float | None:
    """A logged number as a float; ``None`` when absent, not a number, or not finite."""
    if not _numeric(value):
        return None
    return float(value) if math.isfinite(value) else None
