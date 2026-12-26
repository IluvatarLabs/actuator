"""Owner-private SQLite opener with local WAL and network-FS (CIFS/SMB/NFS) dotfile fallback."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

_WAIT_S = 5.0
_NETWORK_FS = frozenset(("cifs", "smb3", "smbfs", "nfs", "nfs4"))
_SHARED_DIRS = frozenset(("/", "/tmp", "/var/tmp", "/private/tmp", "/var", "/Users", "/home"))
_BUSY = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
_BUSY_SAYS = ("database is locked", "database table is locked", "database schema is locked")
_NO_LOCKS = frozenset((2058, 2314, 3594, 3850, 4618, 4874, 5130, 5386))
_NO_LOCKS_SAYS = ("locking protocol", "operation not supported", "cannot change into wal")


def _uri(path: Path, *params: str) -> str:
    return f"file:{quote(str(path.resolve()), safe='/')}?{'&'.join(params)}"


def _set_mode(path: Path, mode: int) -> None:
    if os.name != "nt":
        with contextlib.suppress(OSError):
            if path.stat().st_mode & 0o777 != mode:
                path.chmod(mode)


def ensure_private_dir(directory: Path, mode: int = 0o700) -> Path:
    existed = directory.exists()
    directory.mkdir(parents=True, exist_ok=True, mode=mode)
    if os.name == "nt":
        return directory
    shared = str(directory.resolve()) in _SHARED_DIRS
    with contextlib.suppress(OSError):
        shared = shared or directory.resolve() == Path.home().resolve()
    if not shared and (not existed or directory.stat().st_uid == os.getuid()):
        _set_mode(directory, mode)
    return directory


def precreate_private_file(path: Path, mode: int = 0o600) -> None:
    if os.name == "nt":
        return
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode))
    except FileExistsError:
        _set_mode(path, mode)


def enforce_sqlite_file_modes(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        _set_mode(Path(f"{db_path}{suffix}"), 0o600)


def is_vfs_locking_unsupported(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None) or 0
    said = str(exc).lower()
    if code & 0xFF in _BUSY or any(w in said for w in _BUSY_SAYS):
        return False
    return (
        code in _NO_LOCKS
        or code & 0xFF == sqlite3.SQLITE_PROTOCOL
        or any(w in said for w in _NO_LOCKS_SAYS)
    )


def is_network_fs(db_path: str | Path) -> bool:
    if sys.platform != "linux" or str(db_path) == ":memory:":
        return False
    probe = Path(db_path).expanduser()
    try:
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        where = f"{probe.resolve()}/"
        text = Path("/proc/self/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    over = []
    for at, line in enumerate(text.splitlines()):
        _, point, kind, *_ = line.split()
        for code, char in (("040", " "), ("011", "\t"), ("012", "\n"), ("134", "\\")):
            point = point.replace(f"\\{code}", char)
        point = point.rstrip("/")
        if where.startswith(f"{point}/"):
            over.append((len(point), at, kind.lower()))
    return bool(over) and max(over)[2] in _NETWORK_FS


def _keeps_wal(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(20)
    except OSError:
        return False
    return header[:16] == b"SQLite format 3\x00" and header[18:] == b"\x02\x02"


def open_sqlite(
    db_path: str | Path,
    *,
    read_only: bool = False,
    use_dotfile_vfs: bool = False,
    row_factory: Any = None,
    on_open: Callable[[sqlite3.Connection, bool], None] | None = None,
) -> tuple[sqlite3.Connection, bool]:
    """Open SQLite with WAL on local FS or dotfile VFS + DELETE journal on network FS."""
    path = Path(db_path).expanduser()
    if read_only and not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    remote = is_network_fs(path)
    read_wal = read_only and _keeps_wal(path)

    def connect(native: bool) -> sqlite3.Connection:
        if not native and not read_only and _keeps_wal(path):
            with contextlib.closing(
                sqlite3.connect(_uri(path, "vfs=unix-dotfile"), uri=True, timeout=_WAIT_S)
            ) as c:
                c.execute("PRAGMA locking_mode=EXCLUSIVE;")
                c.execute("PRAGMA journal_mode=DELETE;")
        wanted = ["mode=ro"] * read_only + ["vfs=unix-dotfile"] * (not native)
        conn = sqlite3.connect(
            _uri(path, *wanted) if wanted else str(path), uri=bool(wanted), timeout=_WAIT_S
        )
        try:
            conn.row_factory = row_factory
            if read_wal and not native:
                conn.execute("PRAGMA locking_mode=EXCLUSIVE;")
            if read_only:
                conn.execute("PRAGMA query_only=ON;")
                conn.execute("PRAGMA schema_version;").fetchone()
            else:
                conn.execute(f"PRAGMA journal_mode={'WAL' if native else 'DELETE'};")
                enforce_sqlite_file_modes(path)
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
            if on_open is not None:
                on_open(conn, native)
            if not read_only:
                enforce_sqlite_file_modes(path)
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
            raise
        return conn

    if not use_dotfile_vfs and (read_wal or not remote):
        try:
            return connect(native=True), True
        except sqlite3.OperationalError as exc:
            if not is_vfs_locking_unsupported(exc) and not (remote and read_wal):
                raise
    return connect(native=False), False
