"""Smoothed remaining-time estimator shared by the TRL and MLX progress writers.

Pure Python standard library (zero third-party imports) so the MLX engine can compute
the same tqdm-style ETA as the TRL engine without importing ``torch`` or ``transformers``.
"""

from __future__ import annotations

__all__ = ["MININTERVAL", "SMOOTHING", "_EMA", "TimeLeft"]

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
        self.first_step = step
        self.started = now
        self.sampled = (step, now)  # (step, time) at the last sample
        self.steps = _EMA()
        self.seconds = _EMA()

    def update(self, step: int, now: float) -> None:
        """tqdm's ``update`` (``std.py:1237-1247``, ``:1266-1267``): a sample once
        :data:`MININTERVAL` has passed since the last one and a step has been done."""
        last, then = self.sampled
        steps = step - last
        seconds = now - then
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
            done = step - self.first_step
            elapsed = now - self.started
            rate = done / elapsed if done > 0 and elapsed > 0 else 0.0  # (:550-551)
        return round((total - step) / rate, 3) if rate > 0 and total else None  # (:573)
