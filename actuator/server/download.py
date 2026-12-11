# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""A finished export's files sent to a browser, which may be on another computer (Colab, a
remote server): its one file as it is, or its folder as one ``.zip`` made while it is sent.

The zip stores each file as it is (model weights do not compress), so its whole length is known
before the first byte and is sent as ``Content-Length``, as the one file's is: a download cut
short (the export removed while it is sent, a file changed) raises :class:`Aborted`, and the
server (uvicorn) closes a response that ends short of its ``Content-Length``, so the browser sees
the download fail, never a whole-looking file or archive that lacks part of it. Each file's
CRC-32 is read before the file is sent and written in its header, with no data descriptor, so a
reader that reads an archive front to back (macOS's) needs nothing from its end; the Zip64
records are written past the standard library's own threshold (2 GiB), as ``zipfile`` writes
them. Each file is read again as it is sent and must give the same length and CRC-32, or the
download is cut off. Memory stays at one chunk whatever the size, and nothing is written to
disk.

Nothing outside the export's folder is ever sent: a link is never followed or sent (a folder that
holds one is refused, naming it), only regular files are sent, each must resolve inside the
folder, and each, the one file as each of a zip's, is opened once without following a link and
must be the very file listed (its device, inode and size); what is sent is read from that open
file alone."""

from __future__ import annotations

import errno
import hmac
import os
import re
import secrets
import stat
import struct
import threading
import time
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from actuator.errors import ActuatorRefusal

__all__ = [
    "ARTIFACT_PATH",
    "Aborted",
    "Download",
    "Tickets",
    "file_stream",
    "open_file",
    "plan",
    "zip_stream",
]

ARTIFACT_PATH = re.compile(r"/v0/jobs/([^/]+)/artifact")
"""The download's path; a ticket is taken there alone (``GET``)."""
CHUNK = 1024 * 1024
LIMIT = (1 << 31) - 1
"""Past this, a size or an offset is written in a Zip64 record: the limit past which the standard
library's ``zipfile`` writes them, as some readers take these fields as signed."""
COUNT_LIMIT = zipfile.ZIP_FILECOUNT_LIMIT
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_BINARY = getattr(os, "O_BINARY", 0)
_LINK_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)
"""Windows' links: a symbolic link and a junction (``st_reparse_tag``, set on Windows alone)."""
_UTF8_NAMES = 0x800
_UNIX = 3
_FILE_MODE = (stat.S_IFREG | 0o644) << 16


class Aborted(Exception):
    """A download that cannot be sent whole: it is cut off, never ended as if complete."""


@dataclass(frozen=True)
class Member:
    name: bytes
    path: Path
    size: int
    device: int
    inode: int
    mtime: float
    offset: int


@dataclass(frozen=True)
class Download:
    """What a download sends: ``path``, the one file (``members`` ``None``) or the folder zipped;
    ``name``, the file name it is saved under; ``size``, every byte sent."""

    path: Path
    name: str
    size: int
    members: tuple[Member, ...] | None
    found: os.stat_result


def _refuse(why: str) -> ActuatorRefusal:
    return ActuatorRefusal(f"{why} Nothing was sent.")


def _is_link(found: os.stat_result) -> bool:
    return stat.S_ISLNK(found.st_mode) or getattr(found, "st_reparse_tag", 0) in _LINK_TAGS


def plan(target: Path, root: Path, name: str) -> Download:
    """The download of ``target``, the export's file or its folder ``root``, saved as ``name``
    (with the file's own suffix, or ``.zip`` for the folder). Refused where ``root``, ``target``
    or anything in the folder is a link, is not a regular file or folder, or resolves outside
    ``root``; ``FileNotFoundError`` where it is gone."""
    if _is_link(os.lstat(root)):
        raise _refuse(f"The export's folder {root} is a link, so it is not sent.")
    base = root.resolve(strict=True)
    found = os.lstat(target)
    if _is_link(found):
        raise _refuse(f"{target} is a link, so it is not sent.")
    if not target.resolve(strict=True).is_relative_to(base):
        raise _refuse(f"{target} is outside the export's folder {root}.")
    if stat.S_ISREG(found.st_mode):
        return Download(target, f"{name}{target.suffix}", found.st_size, None, found)
    if not stat.S_ISDIR(found.st_mode):
        raise _refuse(f"{target} is neither a file nor a folder.")
    files = _files(target, base)
    if not files:
        raise _refuse(f"The export's folder {target} holds no files.")
    members, offset = [], 0
    for relative, path, each in files:
        member = Member(
            f"{name}/{relative}".encode(),
            path,
            each.st_size,
            each.st_dev,
            each.st_ino,
            each.st_mtime,
            offset,
        )
        members.append(member)
        offset += len(_local(member, 0)) + member.size
    end = _end(members, offset)
    return Download(target, f"{name}.zip", offset + len(end), tuple(members), found)


def _files(folder: Path, base: Path) -> list[tuple[str, Path, os.stat_result]]:
    """Every regular file under ``folder``, ``(relative path, path, lstat)``, in name order;
    refused at the first link or other kind of entry."""
    found: list[tuple[str, Path, os.stat_result]] = []
    pending = [(folder, "")]
    while pending:
        where, prefix = pending.pop()
        with os.scandir(where) as entries:
            names = sorted(entry.name for entry in entries)
        for entry_name in names:
            path = where / entry_name
            relative = f"{prefix}{entry_name}"
            each = os.lstat(path)  # DirEntry.stat leaves the inode 0 on Windows
            if _is_link(each):
                raise _refuse(f"The export's folder holds a link, {relative}, so it is not sent.")
            if stat.S_ISDIR(each.st_mode):
                pending.append((path, f"{relative}/"))
            elif not stat.S_ISREG(each.st_mode):
                raise _refuse(f"The export's folder holds {relative}, which is not a regular file.")
            elif not path.resolve(strict=True).is_relative_to(base):
                raise _refuse(f"{relative} resolves outside the export's folder.")
            else:
                found.append((relative, path, each))
    return sorted(found, key=lambda item: item[0])


def _dos_time(mtime: float) -> tuple[int, int]:
    """``(time, date)`` as a zip header writes them, the year kept within 1980 to 2107."""
    at = time.localtime(mtime)
    if at.tm_year < 1980:
        return 0, (1 << 5) | 1
    if at.tm_year > 2107:
        return (23 << 11) | (59 << 5) | 29, (127 << 9) | (12 << 5) | 31
    return (
        (at.tm_hour << 11) | (at.tm_min << 5) | (at.tm_sec // 2),
        ((at.tm_year - 1980) << 9) | (at.tm_mon << 5) | at.tm_mday,
    )


def _flags(member: Member) -> int:
    return 0 if member.name.isascii() else _UTF8_NAMES


def _version(member: Member) -> int:
    return 45 if member.size > LIMIT or member.offset > LIMIT else 20


def _local(member: Member, crc: int) -> bytes:
    """The member's local header: its CRC-32 and sizes in it, a Zip64 record holding both sizes
    where the file is past :data:`LIMIT`."""
    big = member.size > LIMIT
    extra = struct.pack("<HHQQ", 1, 16, member.size, member.size) if big else b""
    size = 0xFFFFFFFF if big else member.size
    clock, day = _dos_time(member.mtime)
    return (
        struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,
            _version(member),
            _flags(member),
            zipfile.ZIP_STORED,
            clock,
            day,
            crc,
            size,
            size,
            len(member.name),
            len(extra),
        )
        + member.name
        + extra
    )


def _central(member: Member, crc: int) -> bytes:
    """The member's central directory header: a Zip64 record holding what is past :data:`LIMIT`
    (both sizes, then the offset), in that order, as the format sets it."""
    wide: list[int] = []
    if member.size > LIMIT:
        wide += [member.size, member.size]
    if member.offset > LIMIT:
        wide.append(member.offset)
    extra = struct.pack(f"<HH{len(wide)}Q", 1, 8 * len(wide), *wide) if wide else b""
    size = 0xFFFFFFFF if member.size > LIMIT else member.size
    offset = 0xFFFFFFFF if member.offset > LIMIT else member.offset
    clock, day = _dos_time(member.mtime)
    version = _version(member)
    return (
        struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50,
            (_UNIX << 8) | version,
            version,
            _flags(member),
            zipfile.ZIP_STORED,
            clock,
            day,
            crc,
            size,
            size,
            len(member.name),
            len(extra),
            0,
            0,
            0,
            _FILE_MODE,
            offset,
        )
        + member.name
        + extra
    )


def _end(members: list[Member] | tuple[Member, ...], start: int, crcs: list[int] | None = None) -> bytes:
    """The central directory, from ``start``, and the end records; the Zip64 end record and its
    locator where the count, the directory's offset or its size is past what the end record
    holds (the standard library's rule). ``crcs`` ``None``: zeros, for its length alone."""
    directory = b"".join(
        _central(member, 0 if crcs is None else crc)
        for member, crc in zip(members, crcs or [0] * len(members), strict=True)
    )
    count, size = len(members), len(directory)
    tail = b""
    if count > COUNT_LIMIT or start > LIMIT or size > LIMIT:
        record = start + size
        tail = struct.pack(
            "<IQHHIIQQQQ", 0x06064B50, 44, (_UNIX << 8) | 45, 45, 0, 0, count, count, size, start
        ) + struct.pack("<IIQI", 0x07064B50, 0, record, 1)
    return (
        directory
        + tail
        + struct.pack(
            "<IHHHHIIH",
            0x06054B50,
            0,
            0,
            min(count, 0xFFFF),
            min(count, 0xFFFF),
            min(size, 0xFFFFFFFF),
            min(start, 0xFFFFFFFF),
            0,
        )
    )


def _open(member: Member):
    """``member``'s file, opened without following a link, and the very file listed: a regular
    file of its device, inode and size."""
    try:
        handle = os.open(member.path, os.O_RDONLY | _NOFOLLOW | _BINARY)
    except OSError as exc:
        raise Aborted(f"{member.path} could not be opened ({exc.strerror or exc})") from None
    try:
        now = os.fstat(handle)
        if not (
            stat.S_ISREG(now.st_mode)
            and (now.st_dev, now.st_ino, now.st_size) == (member.device, member.inode, member.size)
        ):
            raise Aborted(f"{member.path} changed since the download began")
    except BaseException:
        os.close(handle)
        raise
    return os.fdopen(handle, "rb", buffering=0)


def _blocks(stream, size: int, path: Path) -> Iterator[bytes]:
    left = size
    while left:
        block = stream.read(min(CHUNK, left))
        if not block:
            raise Aborted(f"{path} is shorter than when the download began")
        left -= len(block)
        yield block


def open_file(download: Download) -> BinaryIO:
    """The one file of ``download`` (``members`` ``None``), opened once without following a link:
    refused unless what opened is a regular file and the very file :func:`plan` found inside the
    export's folder (its device, inode and size), so a file swapped for a link or another file
    since is never sent; ``FileNotFoundError`` where it is gone. :func:`file_stream` reads it."""
    try:
        handle = os.open(download.path, os.O_RDONLY | _NOFOLLOW | _BINARY)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):  # O_NOFOLLOW on a link (EMLINK: FreeBSD's)
            raise _refuse(f"{download.path} is a link, so it is not sent.") from None
        raise _refuse(f"{download.path} could not be opened ({exc.strerror or exc}).") from None
    try:
        now, found = os.fstat(handle), download.found
        if not (
            stat.S_ISREG(now.st_mode)
            and (now.st_dev, now.st_ino, now.st_size) == (found.st_dev, found.st_ino, found.st_size)
        ):
            raise _refuse(
                f"{download.path} changed since the download was asked for, so it is not sent."
            )
    except BaseException:
        os.close(handle)
        raise
    return os.fdopen(handle, "rb", buffering=0)


def file_stream(stream: BinaryIO, download: Download) -> Iterator[bytes]:
    """The one file of ``download`` from ``stream`` (:func:`open_file`), chunk by chunk, closed at
    its end; :class:`Aborted` where it gives less than its planned size."""
    with stream:
        yield from _blocks(stream, download.size, download.path)


def zip_stream(download: Download) -> Iterator[bytes]:
    """The folder of ``download`` as a zip, chunk by chunk: each file read once for its CRC-32
    (an empty chunk after each block, where a client that left can end it), then its header and
    the file again, which must match. :class:`Aborted` where it cannot be sent whole."""
    assert download.members is not None
    crcs: list[int] = []
    sent = 0
    for member in download.members:
        with _open(member) as stream:
            crc = 0
            for block in _blocks(stream, member.size, member.path):
                crc = zlib.crc32(block, crc)
                yield b""
            stream.seek(0)
            header = _local(member, crc)
            yield header
            again = 0
            for block in _blocks(stream, member.size, member.path):
                again = zlib.crc32(block, again)
                yield block
            if again != crc:
                raise Aborted(f"{member.path} changed while it was sent")
        crcs.append(crc)
        sent += len(header) + member.size
    end = _end(download.members, sent, crcs)
    if sent + len(end) != download.size:
        raise Aborted(f"the archive came to {sent + len(end)} bytes, not the {download.size} planned")
    yield end


class Tickets:
    """Download tickets: each for one job's download, taken once, within :data:`seconds` of being
    made; kept in memory only, so a restart ends them. A browser's navigation cannot send the
    key's header, and the key itself in an address would stay in the browser's history and any
    proxy's log, so the app asks for a ticket with the key and the browser fetches with it."""

    seconds = 60.0
    most = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: list[tuple[bytes, str, float]] = []

    def issue(self, job_id: str) -> str:
        ticket = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            kept = [held for held in self._live if held[2] > now]
            self._live = [*kept[-(self.most - 1) :], (ticket.encode(), job_id, now + self.seconds)]
        return ticket

    def take(self, ticket: str, job_id: str) -> bool:
        """Whether ``ticket`` is a live one for ``job_id``'s download; taken (it serves once) when
        it is. Every live ticket is compared, in constant time."""
        given = ticket.encode()
        now = time.monotonic()
        with self._lock:
            match = None
            for index, (held, job, until) in enumerate(self._live):
                if hmac.compare_digest(held, given) and job == job_id and until > now:
                    match = index
            if match is None:
                return False
            del self._live[match]
        return True
