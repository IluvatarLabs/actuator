"""Live training progress display for terminals and verbose logs."""

from __future__ import annotations

import _thread
import contextlib
import math
import os
import select
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

from actuator.io.logs import Tail

AGENT_ADDRESS_FILE = "agent-address.txt"
_STARTING = "Training  loading the model and taking the first steps ..."
_METRICS = (
    ("loss", "loss {}", ".4g"),
    ("eval_loss", "eval loss {}", ".4g"),
    ("reward", "reward {}", ".4g"),
    ("learning_rate", "lr {}", ".2e"),
    ("tokens_per_second", "{} tokens/s", ",.0f"),
    ("eta_s", "ETA {}", ""),
    ("memory_gib", "{} GiB", ".1f"),
)


def reader_gone(*fds: int) -> bool:
    poller = select.poll()
    for fd in fds:
        try:
            os.write(fd, b"")
        except BrokenPipeError:
            return True
        except OSError:
            pass
        poller.register(fd, 0)
    return any(events & select.POLLERR for _, events in poller.poll(0))


def _duration(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return str(seconds)
    minutes, left = divmod(round(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60}h {minutes % 60:02d}m"
    return f"{minutes}m {left:02d}s" if minutes else f"{left}s"


class _View:
    def __init__(self, path: Path, out: TextIO, *, plain: bool, tty: bool) -> None:
        self.log = Tail(path, path.stat().st_size if path.exists() else 0)
        self.out = out
        self.plain = plain
        self.tty = tty
        self.latest: dict[str, Any] = {}
        self.unscored = ""
        self.scored_to: int | None = None
        self.open_row = False
        self.ended = False
        self.agent = self._agent_address()
        if plain:
            self._show(_STARTING)

    def _agent_address(self) -> str:
        with contextlib.suppress(OSError):
            return self.log.path.with_name(AGENT_ADDRESS_FILE).read_text(encoding="utf-8").strip()
        return ""

    def _show(self, text: str) -> None:
        if self.tty and self.plain:
            wide = shutil.get_terminal_size().columns - 1
            self.out.write("\r\x1b[K" + (text if len(text) <= wide else text[: wide - 1] + "…"))
            self.open_row = True
        else:
            self.out.write(f"{text}\n")
        self.out.flush()

    def end_row(self) -> None:
        if self.open_row:
            self.out.write("\n")
            self.out.flush()
        self.open_row = False

    def poll(self) -> None:
        address = self._agent_address()
        if address and address != self.agent:
            self.agent = address
            self.out.write(("\r\x1b[K" if self.open_row else "") + f"Agent address: {address}\n")
            if self.open_row:
                self._show(self._status() if self.latest else _STARTING)
        rows = self.log.rows()
        for row in rows:
            self.latest.update({k: v for k, v in row.items() if v is not None})
            share = (row.get("extra") or {}).get("frac_answers_unscored")
            if isinstance(share, (int, float)):
                since = "so far" if self.scored_to is None else f"since step {self.scored_to}"
                tail = " (training.log says why)" if self.plain else ""
                self.unscored = (
                    f" · {share:.0%} of answers {since} not scored{tail}" if share else ""
                )
                self.scored_to = row.get("step")
        if not rows or self.ended:
            return
        self._show(self._status())
        done = self.latest.get("step", 0) >= (self.latest.get("max_steps") or math.inf)
        if not self.tty or (self.open_row and done):
            self.end_row()
            self.ended = True

    def _status(self) -> str:
        row = {**self.latest, "eta_s": _duration(self.latest.get("eta_s"))}
        step = row.get("step", 0)
        total = row.get("max_steps")
        if self.plain:
            of = f" of {total}" if total is not None else ""
            left = f" · about {row['eta_s']} left" if "eta_s" in self.latest else ""
            extra = row.get("extra") or {}
            trained = extra.get("groups/trained") or 0
            played = extra.get("groups/played") or 0
            some = f" · trained on {trained:.0f} of {played:.0f} groups" if played > trained else ""
            return f"Training  step {step}{of}{some}{left}{self.unscored}"
        shown = [f"step {step}" + (f"/{total}" if total is not None else "")]
        for key, text, spec in _METRICS:
            if key in self.latest:
                v = row[key]
                shown.append(text.format(format(v, spec) if isinstance(v, (int, float)) else v))
        return " · ".join(shown) + self.unscored


@contextlib.contextmanager
def progress(path: Path, *, out: TextIO, tty: bool, plain: bool = False) -> Iterator[None]:
    """Show live run progress for the block; interrupts main when output pipe closes."""
    if not tty and not plain:
        yield
        return
    view = _View(path, out, plain=plain, tty=tty)
    own: tuple[int, ...] = ()
    if not tty:
        with contextlib.suppress(AttributeError, OSError):
            own = (out.fileno(),)
    stop = threading.Event()

    def follow() -> None:
        while not stop.wait(1.0):
            with contextlib.suppress(BrokenPipeError):
                if not reader_gone(*own):
                    view.poll()
                    continue
            _thread.interrupt_main()
            return

    thread = threading.Thread(target=follow, name="actuator-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        view.poll()
        view.end_row()
