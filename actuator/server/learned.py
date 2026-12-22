# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What the app's screens show that the server learns slowly: which listed model this computer
trains best (``GET /v0/models``' ``default``, which reads each model's files from the Hugging Face
Hub), a named model's Hub metadata for previews (``POST /v0/train/preview``), and what installing
the training engine downloads (``GET /v0/addons``, which asks the package index and llama.cpp's
releases). One rule for all of them: a fact is learned in a daemon thread of its own, once
for each state of this computer it depends on, and kept; a request gets it at once, or waits at
most :data:`WAIT` seconds for it (the one that starts learning it; any other, none) and is
answered without it (``null``, shown as unknown); the
server says when it arrives with an event (``models.changed``, ``addons.changed``), and the screen
asks again. A fact learned as unknown (or marked retryable) is learned again after :data:`RETRY`
seconds, a known one in the background after :data:`FRESH`, so a network that comes back is used.
With Offline on, nothing is asked of the network: each learner reads only this computer.

Stdlib only.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable, Hashable
from typing import Any

__all__ = ["FRESH", "RETRY", "WAIT", "Learned", "wait_event"]

WAIT = 2.0
"""The longest a request waits for a fact it does not have yet."""
RETRY = 60.0
"""How long a fact learned as unknown stands before it is learned again."""
FRESH = 600.0
"""How long a known fact stands before it is learned again, in the background."""


def wait_event(
    event: threading.Event,
    timeout: float,
    *,
    stop: threading.Event | None = None,
) -> bool:
    """Wait up to ``timeout`` seconds for ``event``, waking early when ``stop`` is set."""
    if timeout <= 0:
        return event.is_set()
    if stop is None:
        return event.wait(timeout)
    deadline = time.monotonic() + timeout
    while not event.is_set() and not stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        event.wait(min(0.05, remaining))
    return event.is_set()


class Learned:
    """A fact learned by ``learn(key)`` (``key``: the state of this computer it depends on),
    kept per key. ``changed()`` is called when a fact learned in the background differs from the
    one kept before."""

    def __init__(
        self,
        learn: Callable[[Any], Any],
        *,
        changed: Callable[[], None] | None = None,
        wait: float = WAIT,
        retry: float = RETRY,
        fresh: float = FRESH,
        stop: threading.Event | None = None,
        retry_if: Callable[[Any], bool] | None = None,
    ) -> None:
        self._learn = learn
        self._changed = changed
        self._wait = wait
        self._retry = retry
        self._fresh = fresh
        self._stop = stop
        self._retry_if = retry_if or (lambda value: value is None)
        self._lock = threading.Lock()
        self._known: dict[Hashable, tuple[float, Any]] = {}
        self._learning: dict[Hashable, threading.Event] = {}

    def get(self, key: Hashable, *, wait: float | None = None) -> Any:
        """The fact for ``key``: kept, or learned within ``wait`` (default :data:`WAIT`) seconds
        of the request that starts learning it, else ``None``."""
        limit = self._wait if wait is None else max(0.0, wait)
        with self._lock:
            known = self._known.get(key)
            age = None if known is None else time.monotonic() - known[0]
            ttl = self._retry if known is not None and self._retry_if(known[1]) else self._fresh
            stale = age is None or age >= ttl
            done = None
            if stale and key not in self._learning:
                done = self._learning[key] = threading.Event()
                threading.Thread(
                    target=self._run, args=(key, done), daemon=True, name="actuator-learn"
                ).start()
        if known is not None and known[1] is not None:
            return known[1]  # a kept fact is returned immediately while it refreshes in background
        if done is not None:  # the request that starts learning it waits; any other does not
            wait_event(done, limit, stop=self._stop)
        with self._lock:
            known = self._known.get(key)
        return None if known is None else known[1]

    def forget(self) -> None:
        """Drop every kept fact (the computer changed: an add-on was installed)."""
        with self._lock:
            self._known.clear()

    def _run(self, key: Hashable, done: threading.Event) -> None:
        try:
            value = self._learn(key)
        except Exception:  # noqa: BLE001 - unknown, said in the server's log, and asked again
            traceback.print_exc()
            value = None
        with self._lock:
            before = self._known.get(key)
            self._known[key] = (time.monotonic(), value)
            self._learning.pop(key, None)
        done.set()
        if self._changed is not None and (before is None or before[1] != value):
            try:
                self._changed()
            except Exception:  # noqa: BLE001 - a listener's failure never loses the fact
                traceback.print_exc()
