"""The time left of a run, as tqdm's own bars estimate it: smoothed, so slow first steps fade."""

from __future__ import annotations

import io
from typing import Any


class TimeLeft:
    """Counts from ``step``: the steps a resumed run did before took none of its time."""

    def __init__(self, step: int) -> None:
        from tqdm import tqdm  # comes with every trainer, but not with the plain install

        class Quiet(tqdm):
            """A bar that keeps time and draws nothing."""

            monitor_interval = 0

            def display(self, *_: Any, **__: Any) -> None:
                return None

        self.bar = Quiet(initial=step, disable=False, file=io.StringIO())

    def update(self, step: int) -> None:
        self.bar.update(step - self.bar.n)

    def eta(self, step: int, total: int | None) -> float | None:
        """The seconds left at ``step`` of ``total``; ``None`` before the first step is done."""
        told = self.bar.format_dict
        rate = told["rate"] or (step - self.bar.initial) / (told["elapsed"] or 1)
        return round((total - step) / rate, 3) if rate > 0 and total else None
