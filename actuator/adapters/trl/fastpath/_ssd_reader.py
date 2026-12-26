"""Reads a layer's bytes from its weight files on a thread of its own, one layer ahead."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

from actuator.adapters.trl.fastpath._tiers import align_up

_PAGE = 4096


def _aligned(nbytes: int, *, pinned: bool) -> torch.Tensor:
    room = torch.empty(nbytes + _PAGE, dtype=torch.uint8, pin_memory=pinned)
    start = -room.data_ptr() % _PAGE
    return room[start : start + nbytes]


class ShardReader:
    """Two pinned buffers filled in turn, past the page cache where the filesystem allows it."""

    def __init__(self) -> None:
        self._files: dict[str, tuple[int, bool]] = {}
        self._ring: list[torch.Tensor] = []
        self._sent: list[Any] = [None, None]
        self._turn = 0
        self._bounce = torch.empty(0, dtype=torch.uint8)
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="actuator-ssd-io")

    def _open(self, path: str, flags: int) -> tuple[int, bool]:
        self._files[path] = (os.open(path, os.O_RDONLY | flags), bool(flags))
        return self._files[path]

    def _file(self, path: str) -> tuple[int, bool]:
        if path in self._files:
            return self._files[path]
        with contextlib.suppress(OSError):
            return self._open(path, getattr(os, "O_DIRECT", 0))
        return self._open(path, 0)

    def read(self, path: str, offset: int, dst: torch.Tensor) -> None:
        """Fill ``dst`` with the bytes of ``path`` from ``offset`` on."""
        start = offset // _PAGE * _PAGE
        skip = offset - start
        need = skip + dst.numel()
        span = align_up(need, _PAGE)
        straight = need == span and skip == 0 and dst.data_ptr() % _PAGE == 0
        if not straight and self._bounce.numel() < span:
            self._bounce = _aligned(span, pinned=False)
        view = memoryview((dst if straight else self._bounce[:span]).numpy())
        fd, direct = self._file(path)
        done = 0
        while done < need:
            try:
                got = os.preadv(fd, [view[done:]], start + done)
            except OSError:
                if not direct:
                    raise
                os.close(fd)
                fd, direct = self._open(path, 0)
                continue
            if got <= 0:
                raise EOFError(f"Short read on {path}: wanted {need} at {start}, got {done}.")
            done += got
        if not straight:
            dst.copy_(self._bounce[skip:need])

    def submit(
        self,
        nbytes: int,
        files: Sequence[tuple[int, str, int, int]],
        held: Sequence[tuple[int, torch.Tensor]],
    ) -> Future[tuple[int, torch.Tensor]]:
        """Assemble one layer: ``files`` are (place, path, offset, size), ``held`` (place, bytes)."""
        if not self._ring or self._ring[0].numel() < nbytes:
            size = align_up(nbytes, _PAGE)
            self._ring = [_aligned(size, pinned=True), _aligned(size, pinned=True)]
        index = self._turn
        self._turn ^= 1

        def fill() -> tuple[int, torch.Tensor]:
            if self._sent[index] is not None:
                self._sent[index].synchronize()
            buffer = self._ring[index][:nbytes]
            for place, path, offset, size in files:
                self.read(path, offset, buffer[place : place + size])
            for place, kept in held:
                buffer[place : place + kept.numel()].copy_(kept)
            return index, buffer

        return self._thread.submit(fill)

    def sent(self, index: int, event: Any) -> None:
        """Buffer ``index`` may be filled again once ``event`` has passed."""
        self._sent[index] = event

    def forget_events(self) -> None:
        self._sent = [None, None]

    def close(self) -> None:
        self._thread.shutdown(wait=True, cancel_futures=True)
        while self._files:
            os.close(self._files.popitem()[1][0])
