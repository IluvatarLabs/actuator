"""Live training progress for ``actuator train`` and ``actuator run`` (:func:`progress`).

Reads ``<run>/metrics.jsonl`` by byte offset and renders a plain status line (or full
per-step metrics line) without curses or terminal state dependencies.
"""

from __future__ import annotations

import _thread
import contextlib
import json
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

__all__ = ["AGENT_ADDRESS_FILE", "ProgressView", "progress"]

AGENT_ADDRESS_FILE = "agent-address.txt"
"""``<run>/agent-address.txt``: the address of a run's agent proxy (``transform.external_agent``),
one line, which the training process writes while the proxy runs
(``adapters/trl/async_grpo.AsyncAgenticGRPOTrainer``) and the view shows as ``Agent address:
<url>``, since the training's own output goes to ``training.log`` without ``-v``."""

UNSCORED_SHARE = "frac_answers_unscored"
"""The key a container task set's run logs the share of its answers not scored under
(``adapters/trl/environments.UNSCORED_SHARE``), in the progress rows' ``extra``."""


class ProgressView:
    """Follows ``<run>/metrics.jsonl`` (written by ``adapters/trl/progress.py``, or by the mlx
    engine) and shows the training's status: step / max, loss, learning rate, tokens per second,
    ETA and memory, plus an evaluation's loss and a GRPO run's reward when the rows carry them;
    each field shows its latest value. ``plain``: the step of the steps and the time left, in
    words, and nothing else, after a line saying training is starting (:data:`STARTING`), shown
    from the moment the view starts until the first row lands. On a terminal (``tty``) the plain
    status is one line rewritten in place, and the full one is a line of its own at each poll
    that read new rows, so that what else prints while it trains (``-v``'s stage lines, a
    library's log) never lands on its row. Off a terminal the plain status is printed once, when
    the first row lands: training has started.

    Polls ``metrics.jsonl`` by byte offset: only the bytes appended since the last poll, only
    complete lines (a row being written waits for the next poll), and none that were in the file
    when the view started (an earlier run's rows in a reused report directory)."""

    STARTING = "Training  loading the model and taking the first steps ..."
    """The plain status until the first row lands: the model loads (and a reinforcement-learning
    run's vLLM starts), then the trainer takes some steps before it writes its first row (it
    writes one every few steps: TRL's ``logging_steps``, the mlx engine's reports), so the line
    names both and is true while it shows."""

    def __init__(self, path: Path, out: TextIO, *, plain: bool = False, tty: bool = True) -> None:
        self.path = Path(path)
        self.out = out
        self.plain = plain
        self.tty = tty
        self.offset = self.path.stat().st_size if self.path.exists() else 0
        self.partial = b""
        self.latest: dict[str, Any] = {}
        self.drawn = self.ended = False
        # A container task set's share of answers not scored in the latest logging window, with
        # the step that window began after: (since, share); the rows' `extra` carries it
        # (`environments.UNSCORED_SHARE`).
        self.unscored: tuple[int | None, float] = (None, 0.0)
        self.shared_at: int | None = None  # the step of the last row that carried it
        self.agent_file = self.path.with_name(AGENT_ADDRESS_FILE)
        self.agent_shown = self._agent_address()  # one an earlier run left is not shown

    def starting(self) -> None:
        """The plain view's first line, :data:`STARTING`: on a terminal the row the step will
        rewrite, off one a line of its own."""
        if self.tty:
            self._row(self.STARTING)
        else:
            self.out.write(self.STARTING + "\n")
        self.out.flush()

    def poll(self) -> None:
        """Read what landed since the last poll and redraw the line; say the agent proxy's
        address once the training process has written it."""
        address = self._agent_address()
        if address and address != self.agent_shown:
            self.agent_shown = address
            self._say(f"Agent address: {address}")
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except OSError:  # not written yet (it is once training starts), or not readable
            return
        self.offset += len(data)
        *lines, self.partial = (self.partial + data).split(b"\n")
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                self.latest.update({k: v for k, v in row.items() if v is not None})
                share = (row.get("extra") or {}).get(UNSCORED_SHARE)
                if isinstance(share, (int, float)):
                    self.unscored = (self.shared_at, float(share))
                    self.shared_at = row.get("step")
        if lines and not self.ended:
            self._draw()

    def _agent_address(self) -> str | None:
        try:
            return self.agent_file.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None

    def _say(self, text: str) -> None:
        """``text`` as a line of its own, above the plain row a terminal rewrites in place."""
        if self.tty and self.plain and self.drawn and not self.ended:
            self.out.write("\r\x1b[K" + text + "\n")
            self._row(self.status() if self.latest else self.STARTING)
        else:
            self.out.write(text + "\n")
        self.out.flush()

    def finish(self) -> None:
        """End the line, so whatever is printed next starts its own."""
        if self.drawn and not self.ended:
            self.out.write("\n")
            self.out.flush()
        self.ended = True

    def status(self) -> str:
        row = self.latest
        if self.plain:
            done = f"step {row.get('step', 0)}" + (
                f" of {row['max_steps']}" if "max_steps" in row else ""
            )
            left = f" · about {_duration(row['eta_s'])} left" if "eta_s" in row else ""
            return f"Training  {done}{left}{self._unscored(plain=True)}"
        shown = [
            f"step {row.get('step', 0)}" + (f"/{row['max_steps']}" if "max_steps" in row else "")
        ]
        for key, label, spec in (
            ("loss", "loss", ".4g"),
            ("eval_loss", "eval loss", ".4g"),
            ("reward", "reward", ".4g"),
            ("learning_rate", "lr", ".2e"),
        ):
            if key in row:
                shown.append(f"{label} {_as(row[key], spec)}")
        if "tokens_per_second" in row:
            shown.append(f"{_as(row['tokens_per_second'], ',.0f')} tokens/s")
        if "eta_s" in row:
            shown.append(f"ETA {_duration(row['eta_s'])}")
        if "memory_gib" in row:
            shown.append(f"{_as(row['memory_gib'], '.1f')} GiB")
        return " · ".join(shown) + self._unscored(plain=False)

    def _unscored(self, *, plain: bool) -> str:
        """The share of the latest window's answers whose task failed, while it is not zero."""
        since, share = self.unscored
        if not share:
            return ""
        window = "so far" if since is None else f"since step {since}"
        if plain:  # the plain view's output is the run's training.log, which says why
            return f" · {share:.0%} of answers {window} not scored (training.log says why)"
        return f" · {share:.0%} of answers {window} not scored"

    def _draw(self) -> None:
        status = self.status()
        if not (self.tty and self.plain):  # a whole line: every figure, or once off a terminal
            self.out.write(status + "\n")
            self.ended = not self.tty
            self.out.flush()
            return
        self._row(status)
        step = self.latest.get("step")
        total = self.latest.get("max_steps")
        if isinstance(step, int) and isinstance(total, int) and step >= total:
            self.out.write("\n")  # the last step: the run's own output follows on a new line
            self.ended = True
        self.out.flush()

    def _row(self, status: str) -> None:
        """One row, rewritten in place, truncated to the terminal width."""
        width = shutil.get_terminal_size().columns - 1
        self.out.write("\r\x1b[K" + (status if len(status) <= width else status[: width - 1] + "…"))
        self.drawn = True


@contextlib.contextmanager
def progress(
    path: Path, *, out: TextIO, tty: bool, plain: bool = False, interval: float = 1.0
) -> Iterator[None]:
    """The progress while the block runs (the training stage, which this process waits for),
    followed from a thread because the block holds this one: :class:`ProgressView`'s, plain or
    with every figure. Off a terminal (a log file, the Job API's log, a pipe) a line rewritten in
    place is noise and the rows are in the file, so only the plain view's two lines, that
    training is starting and that it has started. Off a terminal the thread also asks, each time
    it wakes, whether ``out`` has lost its reader (``_main._reader_gone``), as a failed write of
    its own tells it too; then it prints nothing and stops the block as Ctrl-C does:
    ``_thread.interrupt_main`` runs the SIGINT handler the main thread has set (``launch._call``'s),
    and does nothing where this process ignores SIGINT, whose next write then ends it
    (``_main.main``). A terminal is not asked: it hangs up, it does not lose its reader."""
    if not tty and not plain:
        yield
        return
    from actuator.cli._main import _reader_gone

    view = ProgressView(path, out, plain=plain, tty=tty)
    if plain:
        view.starting()
    own: tuple[int, ...] = ()  # the descriptor asked: `out`'s, off a terminal, where it has one
    if not tty:
        with contextlib.suppress(AttributeError, OSError):  # a stream in memory has no reader
            own = (out.fileno(),)
    stop = threading.Event()

    def follow() -> None:
        while not stop.wait(interval):
            try:
                if not _reader_gone(*own):
                    view.poll()
                    continue
            except BrokenPipeError:  # a write since the last question found no reader
                pass
            _thread.interrupt_main()  # `out` has no reader: nothing more is said here
            return

    thread = threading.Thread(target=follow, name="actuator-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        view.poll()
        view.finish()


def _as(value: Any, spec: str) -> str:
    return format(value, spec) if isinstance(value, (int, float)) else str(value)


def _duration(seconds: Any) -> str:
    """``3m 05s``, ``1h 02m``: an ETA to the second is noise past the first hour."""
    if not isinstance(seconds, (int, float)):
        return str(seconds)
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"
