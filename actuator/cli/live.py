"""The live view: ``actuator watch REPORT`` and ``actuator run --live``, and the
progress ``train`` and ``run`` print while a model trains (:func:`progress`).

A plain refreshing print, not ``curses``: the view is an append-only stream of the
records a reader needs (each printed once, in ``seq`` order, as it lands) plus, on
a terminal, one status line rewritten in place with ``\\r``. That is a few lines of
stdlib, works the same through a pipe or a log file, and needs no screen state;
``curses`` would add a full-screen redraw, terminal setup and teardown, and a second
code path for non-terminals, to show the same numbers.

Every line is read from the run's own audit log through
:func:`~actuator.audit.log.read_audit_log`, which stitches the rollover parts
(``audit.jsonl.N`` … ``audit.jsonl``) in causal order, repeats a read that a rollover
overlapped, and leaves a torn last line out until it is complete. A record is printed
only when its ``seq`` is beyond the last one printed, so nothing is shown twice and,
the writer's ``seq`` being monotone, nothing landed earlier is skipped, even when
retention evicts the oldest part (a position in the list would shift; a ``seq`` does
not).
"""

from __future__ import annotations

import _thread
import contextlib
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

AUDIT_FILENAME = "audit.jsonl"


def _read_audit_rows(path: Path) -> tuple[dict[str, Any], ...]:
    """Read audit JSONL rollover parts via ``actuator.audit.log`` (with stdlib fallback)."""
    try:
        from actuator.audit.log import read_audit_log

        return read_audit_log(path).rows
    except ModuleNotFoundError:
        pass
    target = Path(path)
    if not target.parent.exists():
        return ()
    prefix = f"{target.name}."
    numbered: list[tuple[int, Path]] = []
    for candidate in target.parent.glob(f"{target.name}.*"):
        suffix = candidate.name.removeprefix(prefix)
        if candidate.is_file() and suffix.isdigit() and int(suffix) >= 1:
            numbered.append((int(suffix), candidate))
    parts = [c for _, c in sorted(numbered, reverse=True)]
    if target.is_file():
        parts.append(target)
    rows: list[dict[str, Any]] = []
    for part in parts:
        try:
            text = part.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, Mapping):
                rows.append(dict(obj))
    return tuple(rows)


def _withheld_by(write: Mapping[str, Any], row: Mapping[str, Any]) -> str | None:
    try:
        from actuator.audit.narrate import withheld_by

        return withheld_by(write, row)
    except ModuleNotFoundError:
        return write.get("suppressed_by") or row.get("suppressed_by")

__all__ = ["LiveView", "ProgressView", "progress", "run_live", "watch"]

UNSCORED_SHARE = "frac_answers_unscored"
"""The key a container task set's run logs the share of its answers not scored under
(``adapters/trl/environments.UNSCORED_SHARE``), in the progress rows' ``extra``."""

_QUIET = ("seq", "step", "ts", "type", "kind", "run_id", "branch_id", "audit_chain")


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, (int, float)) else str(value)


class LiveView:
    """Follows one audit log: prints each record a reader needs once, in ``seq``
    order, and on a terminal a status line (step, elapsed time, each sensor with the
    target a controller holds it to, each controller's rung, writes applied and
    withheld, the gate)."""

    def __init__(self, log: Path, out: TextIO, *, tty: bool) -> None:
        self.log, self.out, self.tty = Path(log), out, tty
        self.shown = -1  # the highest seq printed
        self.ended = False
        self.step: Any = None
        self.first_ts: float | None = None
        self.last_ts: float | None = None
        self.modes: dict[str, str] = {}
        self.signals: dict[str, Any] = {}
        self.targets: dict[str, dict[str, str]] = {}
        self.applied = self.withheld = 0

    def poll(self) -> bool:
        """Print what landed since the last poll; ``True`` once the run has ended."""
        lines = []
        for row in _read_audit_rows(self.log):  # in seq order, the file's order
            if int(row.get("seq", -1)) <= self.shown:
                continue
            self.shown = int(row["seq"])
            text = self._absorb(row)
            if text:
                lines.append(f"#{row['seq']:<6} step {_number(self.step):<7} {text}")
        if self.tty:
            self.out.write("\r\x1b[K")
        for line in lines:
            self.out.write(line + "\n")
        if self.tty:
            # One row, rewritten in place: a line wider than the terminal would wrap,
            # and the clear above erases only the row the cursor is on.
            width = shutil.get_terminal_size().columns - 1
            status = self.status()
            self.out.write(status if len(status) <= width else status[: width - 1] + "…")
        self.out.flush()
        return self.ended

    def finish(self) -> None:
        if self.tty:
            self.out.write("\r\x1b[K")
        if self.first_ts is None and (self.log.parent / "receipt.json").is_file():
            # A finished run that kept no control log: control was omitted.
            self.out.write("no control log to follow: this run attached no control system\n")
        else:
            self.out.write(self.status() + "\n")
        self.out.flush()

    def status(self) -> str:
        if self.first_ts is None:
            return f"waiting for {self.log} (written once training starts)"
        sensors = []
        for name, value in sorted(self.signals.items()):
            held = self.targets.get(name, {})
            sensors.append(
                f"{name} {_number(value)}"
                + (f" ({', '.join(f'{c} {t}' for c, t in sorted(held.items()))})" if held else "")
            )
        rungs = ", ".join(f"{cid} {mode}" for cid, mode in sorted(self.modes.items()))
        return " · ".join(
            [
                f"step {_number(self.step)}",
                f"{(self.last_ts or 0.0) - self.first_ts:.1f}s",
                *sensors,
                rungs or "no controllers",
                f"writes applied {self.applied}, withheld {self.withheld}",
                "gate: decided after training" if not self.ended else "training ended",
            ]
        )

    def _absorb(self, row: Mapping[str, Any]) -> str | None:
        """Update the status from one record; the line to print, or ``None``."""
        ts = row.get("ts")
        if isinstance(ts, (int, float)):
            self.first_ts = ts if self.first_ts is None else self.first_ts
            self.last_ts = ts
        for key in ("step", "step_decided", "applied_at_step"):
            if row.get(key) is not None:
                self.step = row[key]
                break
        if row.get("type") == "decision":
            return self._decision(row)
        if row.get("type") == "outcome":
            verb = dict(row.get("verb") or {})
            result = "confirmed" if row.get("ok") else f"NOT confirmed ({row.get('error')})"
            return f"outcome of #{row.get('ref_seq')}: {verb.get('kind', 'write')} {result}"
        kind = str(row.get("kind", ""))
        if kind == "sensor.trace":
            for name, reading in dict(row.get("signals") or {}).items():
                self.signals[name] = dict(reading).get("value")
            return None
        if kind == "run.start":
            self.modes = {str(c["id"]): str(c["mode"]) for c in row.get("controllers", ())}
            return "run started: " + (
                ", ".join(f"{cid} ({mode})" for cid, mode in self.modes.items()) or "no controllers"
            )
        if kind == "mode.change":
            self.modes[str(row.get("controller"))] = str(row.get("to"))
            return f"{row.get('controller')}: {row.get('from')} -> {row.get('to')} ({row.get('reason')})"
        if kind == "guardrail.transition":
            return f"{row.get('guard')}: {row.get('from')} -> {row.get('to')} ({row.get('reason')})"
        if kind == "phase.change":
            return f"phase {row.get('from')} -> {row.get('to')}"
        if kind == "run.end":
            self.ended = True
            return f"run ended: {row.get('status')}"
        if kind == "preflight":
            return f"preflight {row.get('verdict')}"
        detail = ", ".join(f"{k}={v}" for k, v in sorted(row.items()) if k not in _QUIET)
        return f"{kind}: {detail[:160]}"

    def _decision(self, row: Mapping[str, Any]) -> str | None:
        cid = str(dict(row.get("controller") or {}).get("id", ""))
        internal = dict(row.get("internal") or {})
        diag = dict(internal.get("diag") or {})
        if internal.get("band"):  # a PI holding a band: its edges
            held = f"band {_number(internal['band'][0])} to {_number(internal['band'][1])}"
        elif internal.get("setpoint") is not None:  # a PI: the setpoint it regulates to
            held = f"target {_number(internal['setpoint'])}"
        elif diag.get("threshold") is not None:  # a guardrail: the limit it trips at
            held = f"trips {diag.get('direction', 'at')} {_number(diag['threshold'])}"
        else:
            held = None
        if held:
            for reading in row.get("inputs", ()):
                self.targets.setdefault(str(reading.get("name")), {})[cid] = held
        decision = dict(row.get("decision") or {})
        parts = []
        for write in decision.get("writes", ()):
            if _withheld_by(write, row):
                self.withheld += 1
                continue
            self.applied += 1
            parts.append(
                f"{cid} wrote {write.get('knob')} {_number(write.get('current'))} -> "
                f"{_number(write.get('applied'))}"
            )
        for verb in decision.get("verbs", ()):
            reason = dict(verb.get("params") or {}).get("reason") or row.get("cause")
            held = f", withheld ({row['suppressed_by']})" if row.get("suppressed_by") else ""
            parts.append(f"{cid} requested {verb.get('kind')} ({reason}){held}")
        for effect in decision.get("effects", ()):
            parts.append(f"{cid} effect {effect.get('kind')}")
        return "; ".join(parts) or None


def watch(
    log: Path,
    *,
    out: TextIO,
    tty: bool,
    interval: float = 1.0,
    done: Callable[[], bool] = lambda: False,
) -> LiveView:
    """Follow ``log`` until the run ends, ``done()`` says to stop, or Ctrl-C."""
    view = LiveView(log, out, tty=tty)
    try:
        while not view.poll() and not done():
            time.sleep(interval)
        view.poll()  # whatever landed before the run stopped
    except KeyboardInterrupt:
        # Stops the view. Under `run --live` the terminal's Ctrl-C reaches the run as
        # well (one process group), and the run stops without a receipt.
        pass
    view.finish()
    return view


def run_live(argv: Sequence[str], report: Path) -> int:
    """``actuator run --live``: the run in a child process with its output held,
    the view in the foreground, then the run's own output and exit code. Ctrl-C stops the view
    and reaches the run as well, which says what it kept; its output is shown once it has
    ended, whatever Ctrl-C does meanwhile."""
    stale = (report / AUDIT_FILENAME).exists()  # an earlier run's record: `run` refuses it
    command = [sys.executable, "-m", "actuator.cli", *(a for a in argv if a != "--live")]
    with tempfile.TemporaryFile("w+") as stdout, tempfile.TemporaryFile("w+") as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr, text=True)
        try:
            if not stale:
                watch(
                    report / AUDIT_FILENAME,
                    out=sys.stdout,
                    tty=sys.stdout.isatty(),
                    done=lambda: child.poll() is not None,
                )
        except KeyboardInterrupt:  # one outside the view's own loop: the view has stopped
            pass
        while True:
            try:
                code = child.wait()
                break
            except KeyboardInterrupt:  # it reached the run too (one process group), which stops
                continue
        # The run has ended: Ctrl-C stops nothing more, and is ignored while its output is shown.
        # Inline, so none lands between here and the change (`signal.signal` raises one already
        # on its way before changing the handler, and the loop takes it).
        while True:
            try:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                break
            except KeyboardInterrupt:
                continue
        for held, stream in ((stdout, sys.stdout), (stderr, sys.stderr)):
            held.seek(0)
            stream.write(held.read())
    return code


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

    Read as :class:`LiveView` reads the audit log, by polling, but by offset: only the bytes
    appended since the last poll, only complete lines (a row being written waits for the next
    poll), and none that were in the file when the view started (an earlier run's rows in a
    reused report directory)."""

    STARTING = "Training  loading the model and taking the first steps ..."
    """The plain status until the first row lands: the model loads (and a reinforcement-learning
    run's vLLM starts), then the trainer takes some steps before it writes its first row (it
    writes one every few steps: TRL's ``logging_steps``, the mlx engine's reports), so the line
    names both and is true while it shows."""

    def __init__(self, path: Path, out: TextIO, *, plain: bool = False, tty: bool = True) -> None:
        self.path, self.out, self.plain, self.tty = Path(path), out, plain, tty
        self.offset = self.path.stat().st_size if self.path.exists() else 0
        self.partial = b""
        self.latest: dict[str, Any] = {}
        self.drawn = self.ended = False
        # A container task set's share of answers not scored in the latest logging window, with
        # the step that window began after: (since, share); the rows' `extra` carries it
        # (`environments.UNSCORED_SHARE`).
        self.unscored: tuple[int | None, float] = (None, 0.0)
        self.shared_at: int | None = None  # the step of the last row that carried it

    def starting(self) -> None:
        """The plain view's first line, :data:`STARTING`: on a terminal the row the step will
        rewrite, off one a line of its own."""
        if self.tty:
            self._row(self.STARTING)
        else:
            self.out.write(self.STARTING + "\n")
        self.out.flush()

    def poll(self) -> None:
        """Read what landed since the last poll and redraw the line."""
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
                    self.unscored, self.shared_at = (self.shared_at, float(share)), row.get("step")
        if lines and not self.ended:
            self._draw()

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
        step, total = self.latest.get("step"), self.latest.get("max_steps")
        if isinstance(step, int) and isinstance(total, int) and step >= total:
            self.out.write("\n")  # the last step: the run's own output follows on a new line
            self.ended = True
        self.out.flush()

    def _row(self, status: str) -> None:
        """One row, rewritten in place, cut to the terminal's width as LiveView's is."""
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
