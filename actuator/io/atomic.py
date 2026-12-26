"""Atomic file/directory writes, cross-platform file locks, and streaming JSONL readers."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, NoReturn

from actuator.errors import ActuatorRefusal

_HELD = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK})
_UNSUPPORTED = frozenset({errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP})


def _lock(fd: int, *, wait: bool = False, release: bool = False) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            take = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(fd, fcntl.LOCK_UN if release else take)
    except OSError as exc:
        if exc.errno in _HELD:
            return False
        raise
    return True


@contextlib.contextmanager
def file_lock(
    path: str | Path,
    *,
    timeout: float | None = None,
    error_cls: type[ActuatorRefusal] = ActuatorRefusal,
) -> Iterator[BinaryIO]:
    target = Path(path)

    def refuse(why: str, *, code: str = "refused", unsupported: bool = False) -> NoReturn:
        raise error_cls(
            f"Lock file {target} {why}.",
            code=code,
            facts={"path": str(target), "unsupported": unsupported},
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, name, 0)
    try:
        fd = os.open(target, flags, 0o600)
    except OSError as exc:
        refuse(f"cannot be opened ({exc})")
    with os.fdopen(fd, "r+b", buffering=0) as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            refuse("is not a plain file with a single name")
        began = time.monotonic()
        try:
            while not _lock(fd, wait=timeout is None):
                if timeout is not None and time.monotonic() - began >= timeout:
                    refuse(f"is held elsewhere (waited {timeout:g} s)", code="in_use")
                time.sleep(0.05)
        except OSError as exc:
            refuse(f"cannot be locked ({exc})", unsupported=exc.errno in _UNSUPPORTED)
        try:
            yield handle
        finally:
            with contextlib.suppress(OSError):
                _lock(fd, release=True)


def _chmod(path: Path, mode: int | None) -> None:
    if mode is None:
        return
    try:
        path.chmod(mode)
    except OSError:
        if os.name != "nt":
            raise


def atomic_write_bytes(
    path: str | Path, data: bytes, *, mode: int | None = None, dir_mode: int | None = None
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _chmod(target.parent, dir_mode)
    fd, written = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(fd)
        _chmod(Path(written), mode)
        os.replace(written, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(written)
        raise
    return target


def atomic_write_text(path: str | Path, text: str, **how: Any) -> Path:
    return atomic_write_bytes(path, text.encode(), **how)


def _json_line(value: Any, **how: Any) -> bytes:
    try:
        return f"{json.dumps(value, **how)}\n".encode()
    except UnicodeEncodeError:
        return f"{json.dumps(value, **(how | {'ensure_ascii': True}))}\n".encode()


def atomic_write_json(
    path: str | Path,
    obj: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    **how: Any,
) -> Path:
    return atomic_write_bytes(
        path, _json_line(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii), **how
    )


def atomic_write_jsonl(
    path: str | Path, rows: Iterable[Any], *, sort_keys: bool = False, **how: Any
) -> Path:
    shape = {"sort_keys": sort_keys, "ensure_ascii": False, "separators": (",", ":")}
    return atomic_write_bytes(path, b"".join(_json_line(r, **shape) for r in rows), **how)


def _sync_folder(path: Path) -> None:
    if os.name != "nt":
        with contextlib.suppress(OSError):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


@contextlib.contextmanager
def atomic_stage_dir(
    target_dir: str | Path,
    *,
    stage_dir: str | Path | None = None,
    backup_dir: str | Path | None = None,
) -> Iterator[Path]:
    target = Path(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    this = f"{target.name}-{uuid.uuid4().hex[:8]}"
    staged = Path(stage_dir or target.with_name(f".tmp-{this}"))
    replaced = Path(backup_dir or target.with_name(f".old-{this}"))
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir()
    try:
        yield staged
        _sync_folder(staged)
        if target.exists():
            shutil.rmtree(replaced, ignore_errors=True)
            os.replace(target, replaced)
        try:
            os.replace(staged, target)
        except BaseException:
            if replaced.exists() and not target.exists():
                with contextlib.suppress(OSError):
                    os.replace(replaced, target)
            raise
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    _sync_folder(target.parent)
    shutil.rmtree(replaced, ignore_errors=True)


def recover_atomic_dir(
    target_dir: str | Path, *, candidates: Iterable[str | Path], is_valid: Callable[[Path], bool]
) -> tuple[Path | None, str | None]:
    target = Path(target_dir)
    if target.is_dir() and is_valid(target):
        return target, None
    for spare in map(Path, candidates):
        if spare.is_dir() and is_valid(spare):
            if target.exists():
                os.replace(target, target.with_name(f"{target.name}.unreadable-{int(time.time())}"))
            os.replace(spare, target)
            _sync_folder(target.parent)
            return target, spare.name
    return None, None


def read_json(path: str | Path) -> dict[str, Any] | None:
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def iter_jsonl_text_numbered(text: str) -> Iterator[tuple[int, str]]:
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.removesuffix("\r")
        if line.strip():
            yield number, line


def iter_jsonl_text(text: str) -> Iterator[str]:
    return (line for _, line in iter_jsonl_text_numbered(text))


def iter_jsonl_lines_numbered(
    path: str | Path, *, encoding: str = "utf-8"
) -> Iterator[tuple[int, str]]:
    with Path(path).open("rb") as stream:
        for number, raw in enumerate(stream, start=1):
            line = raw.removesuffix(b"\n").removesuffix(b"\r").decode(encoding)
            if line.strip():
                yield number, line


def iter_jsonl_lines(path: str | Path, *, encoding: str = "utf-8") -> Iterator[str]:
    return (line for _, line in iter_jsonl_lines_numbered(path, encoding=encoding))
