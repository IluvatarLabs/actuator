# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""An export sent as one file or as a zip written while it is sent, and one-time tickets for it."""

from __future__ import annotations

import os
import re
import stat
import threading
import time
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from actuator.errors import ActuatorRefusal
from actuator.io.safe_tree import is_symlink_stat, scan_regular_tree
from actuator.net.auth import constant_time_equal, generate_token

ARTIFACT_PATH = re.compile(r"/v0/jobs/([^/]+)/artifact")
_BLOCK = 1024 * 1024
_LIMIT = (1 << 31) - 1
"""The size from which ``zipfile`` writes 64-bit headers."""
_OPEN_AS_IS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


@dataclass(frozen=True)
class SentFile:
    path: Path
    name: str
    found: os.stat_result

    def open(self) -> BinaryIO:
        """The file, unless something else is in its place by now."""
        try:
            stream = os.fdopen(os.open(self.path, _OPEN_AS_IS), "rb", buffering=0)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ActuatorRefusal(f"{self.path} cannot be read: {exc.strerror or exc}.") from None
        now = os.fstat(stream.fileno())
        if not stat.S_ISREG(now.st_mode) or _identity(now) != _identity(self.found):
            stream.close()
            raise ActuatorRefusal(f"{self.path} changed since the download was asked for.")
        return stream

    def blocks(self, stream: BinaryIO) -> Iterator[bytes]:
        left = self.found.st_size
        while left:
            block = stream.read(min(_BLOCK, left))
            if not block:
                raise ActuatorRefusal(f"{self.path} became shorter while it was sent.")
            left -= len(block)
            yield block
        if stream.read(1):
            raise ActuatorRefusal(f"{self.path} became longer while it was sent.")


@dataclass(frozen=True)
class Download:
    name: str
    size: int
    files: Sequence[SentFile]
    zipped: bool


def _identity(found: os.stat_result) -> tuple[int, int, int]:
    return found.st_dev, found.st_ino, found.st_size


def plan(target: Path, root: Path, name: str) -> Download:
    """What is sent for ``target``, a file or folder inside ``root`` and behind no link."""

    def refused(why: str) -> ActuatorRefusal:
        return ActuatorRefusal(f"{why} Nothing was sent.")

    if is_symlink_stat(os.lstat(root)):
        raise refused(f"Export folder {root} is a link.")
    base = root.resolve(strict=True)
    found = os.lstat(target)
    if is_symlink_stat(found):
        raise refused(f"{target} is a link.")
    if not target.resolve(strict=True).is_relative_to(base):
        raise refused(f"{target} is outside {root}.")
    if stat.S_ISREG(found.st_mode):
        file = SentFile(target, f"{name}{target.suffix}", found)
        return Download(file.name, found.st_size, [file], zipped=False)
    held, problems = scan_regular_tree(target, base, label="export", validate_paths=False)
    if problems or not held:
        raise refused(f"{'; '.join(problems[:3]) or f'Export folder {target} holds no files'}.")
    files = [SentFile(target / rel, f"{name}/{rel}", os.lstat(target / rel)) for rel in held]
    return Download(f"{name}.zip", _zip_size(files), files, zipped=True)


def _is_big(size: int) -> bool:
    """Whether ``zipfile`` plans 64-bit headers for a member of this size."""
    return size * 1.05 > _LIMIT


def _zip_size(files: Sequence[SentFile]) -> int:
    """The size of the zip :func:`zip_stream` sends: the files, and the headers ``zipfile`` adds."""
    at = directory = 0
    for file in files:
        size = file.found.st_size
        name = len(file.name.encode())
        wide = 2 * (size > _LIMIT) + (at > _LIMIT)
        directory += 46 + name + (4 + 8 * wide if wide else 0)
        at += 30 + name + size + (20 + 24 if _is_big(size) else 16)
    far = len(files) > zipfile.ZIP_FILECOUNT_LIMIT or max(at, directory) > _LIMIT
    return at + directory + 22 + (56 + 20 if far else 0)


class _Outbox:
    """What ``zipfile`` has written and has not been sent yet."""

    def __init__(self) -> None:
        self.held: list[bytes] = []
        self.sent = 0

    def write(self, data: bytes) -> int:
        self.held.append(data)
        return len(data)

    def flush(self) -> None:
        """``zipfile`` flushes what it writes to; sending is what empties this."""

    def take(self) -> list[bytes]:
        taken = self.held
        self.held = []
        self.sent += sum(map(len, taken))
        return taken


def zip_stream(download: Download) -> Iterator[bytes]:
    out = _Outbox()
    with zipfile.ZipFile(out, "w") as archive:
        for file in download.files:
            entry = zipfile.ZipInfo.from_file(file.path, file.name, strict_timestamps=False)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            entry.file_size = file.found.st_size
            big = _is_big(entry.file_size)
            with file.open() as stream, archive.open(entry, "w", force_zip64=big) as member:
                for block in file.blocks(stream):
                    member.write(block)
                    yield from out.take()
    yield from out.take()
    if out.sent != download.size:
        raise ActuatorRefusal(f"{download.name} came out at {out.sent}, not {download.size} bytes.")


def file_stream(download: Download, stream: BinaryIO) -> Iterator[bytes]:
    with stream:
        yield from download.files[0].blocks(stream)


class Tickets:
    """Tickets a browser downloads with: each for one job, once, and for a short time."""

    seconds = 60.0
    most = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: dict[str, tuple[str, float]] = {}

    def issue(self, job_id: str) -> str:
        ticket = generate_token(32)
        now = time.monotonic()
        with self._lock:
            live = [held for held in self._live.items() if held[1][1] > now]
            self._live = {**dict(live[1 - self.most :]), ticket: (job_id, now + self.seconds)}
        return ticket

    def take(self, ticket: str, job_id: str) -> bool:
        with self._lock:
            known = next((held for held in self._live if constant_time_equal(held, ticket)), "")
            job, until = self._live.get(known, ("", 0.0))
            if job != job_id or until <= time.monotonic():
                return False
            del self._live[known]
        return True
