"""Persistent PyTorch compile-artifact cache (Mega-cache) for Actuator's fast path.

Pre-loads and persists PyTorch's native ``torch.compiler.load_cache_artifacts()`` /
``save_cache_artifacts()`` bundles under ``~/.cache/actuator/compile_cache/`` (overridable via
``ACTUATOR_COMPILE_CACHE_DIR``; disabled via ``ACTUATOR_COMPILE_CACHE=0``), keyed strictly on
Python, PyTorch, CUDA/HIP, Triton, Transformers, Actuator, GPU SM/arch, model type, and effective
compile options.

Also exposes :func:`ensure_persistent_cache_env` (zero-torch, pure stdlib) so
``actuator/cli/launch.py`` can pin ``TORCHINDUCTOR_CACHE_DIR`` and ``TRITON_CACHE_DIR`` before
``import torch`` and preserve them across Harbor/harness ``TMPDIR`` overrides.

**Security model:** Compiled artifacts are executable code. On POSIX systems, cache persistence is
enabled by default and **fails closed**: every ancestor directory, the per-key directory, lock
file, manifest, and bundle file are checked with ``lstat`` / ``O_NOFOLLOW`` / ``fstat`` to reject
symlinks, foreign ownership, and group/world-writable paths. On non-POSIX systems, cache loading
requires explicit opt-in (``ACTUATOR_COMPILE_CACHE=1``). All public load/save calls are
best-effort and never raise into training.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import hashlib
import json
import os
import secrets
import stat
import sys
import time
from collections.abc import Iterator, Mapping, MutableMapping
from typing import Any

__all__ = [
    "CACHE_DIR_ENV",
    "CACHE_ENABLE_ENV",
    "ensure_persistent_cache_env",
    "has_cached_bundle",
    "is_enabled",
    "load",
    "save",
    "status",
]

CACHE_ENABLE_ENV = "ACTUATOR_COMPILE_CACHE"
CACHE_DIR_ENV = "ACTUATOR_COMPILE_CACHE_DIR"
_VERBOSE_ENV = "ACTUATOR_COMPILE_CACHE_VERBOSE"

_FORMAT_VERSION = 1
_MANIFEST_FILENAME = "manifest.json"
_BUNDLE_PREFIX = "bundle-"
_BUNDLE_SUFFIX = ".bin"
_LOCK_FILENAME = ".lock"
_LOCK_TIMEOUT_S = 60.0
_LOCK_POLL_S = 0.05
_COMPILE_LOCK_TIMEOUT_S = 30.0
_TMP_SWEEP_GRACE_S = 60.0

_SINGLE_ENTRY_ARTIFACT_KINDS = frozenset(
    {
        "AutotuneCacheArtifact",
        "PGOCacheArtifact",
        "PrecompileCacheArtifact",
        "AUTOTUNE",
        "PGO",
    }
)
_RETIMED_ARTIFACT_KINDS = frozenset({"AutotuneCacheArtifact", "AUTOTUNE"})

_STATE: dict[str, Any] = {
    "armed": False,
    "loaded_key": None,
    "hit": False,
    "entries": [],
    "regions": {},
    "atexit_registered": False,
}


def _verbose() -> bool:
    return os.environ.get(_VERBOSE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _log(msg: str) -> None:
    if _verbose():
        print(f"compile_cache: {msg}", flush=True)


def is_enabled() -> bool:
    """Whether persistent compile artifact caching is enabled in this process."""
    raw = os.environ.get(CACHE_ENABLE_ENV, "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    return os.name == "posix"


def _default_actuator_cache_base() -> str | None:
    home = os.path.expanduser("~")
    if home == "~" or not os.path.isdir(home):
        return None
    # Do not call os.path.realpath() here so symlinks on ~/.cache or ~/.cache/actuator
    # remain visible to os.lstat() trust checks.
    return os.path.abspath(os.path.join(home, ".cache", "actuator"))


def _harden_default_cache_base(base: str) -> None:
    """Tighten an existing user-owned ``~/.cache/actuator`` directory from default Ubuntu
    ``umask 0002`` (``0775``) to owner-only when its parent ``~/.cache`` is already trusted.

    Never touches arbitrary user-supplied ``ACTUATOR_COMPILE_CACHE_DIR`` parents, symlinks,
    foreign-owned directories, sticky directories, or world-writable directories.
    """
    if os.name != "posix":
        return
    try:
        parent = os.path.dirname(base)
        if not _is_trusted_dir(parent, allow_missing=False):
            return
        st = os.lstat(base)
        if (
            not stat.S_ISLNK(st.st_mode)
            and stat.S_ISDIR(st.st_mode)
            and st.st_uid == os.geteuid()
            and (st.st_mode & stat.S_ISVTX) == 0
            and (st.st_mode & 0o002) == 0
            and (st.st_mode & 0o020) != 0
        ):
            os.chmod(base, st.st_mode & ~0o022)
    except OSError:
        pass


def _cache_root() -> str | None:
    override = os.environ.get(CACHE_DIR_ENV, "").strip()
    if override:
        expanded = os.path.expanduser(override)
        if expanded.startswith("~"):
            return None
        # Keep symlinks intact so _is_trusted_dir() rejects symlinked cache roots via lstat.
        return os.path.abspath(expanded)
    base = _default_actuator_cache_base()
    if base is None:
        return None
    _harden_default_cache_base(base)
    return os.path.abspath(os.path.join(base, "compile_cache"))


def _is_trusted_dir(path: str | None, *, allow_missing: bool = True) -> bool:
    """Verify that ``path`` and every existing ancestor are safe on POSIX.

    Enforces:
    - No symlinks (``S_ISLNK`` rejected via ``os.lstat``) on ``path`` or any ancestor.
    - Cache/key target directory is owned by ``geteuid()`` and has NO group/other write bits
      (``(mode & 0o022) == 0``), regardless of sticky bit.
    - Every ancestor directory up to ``/`` is owned by root (``0``) or the current user
      (``getuid()`` / ``geteuid()``), with group/other write bits allowed only on root-owned
      sticky system directories (e.g. ``/tmp``).
    """
    if path is None:
        return False
    try:
        if os.name != "posix":
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                return allow_missing
            return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)

        uid = os.getuid()
        euid = os.geteuid()
        trusted_ancestor_uids = {0, uid, euid}
        target = os.path.abspath(os.fspath(path))
        current = target
        target_exists = False
        while True:
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                st = None
            if st is not None:
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    return False
                if current == target:
                    target_exists = True
                    if st.st_uid != euid:
                        return False
                    if st.st_mode & 0o022:
                        return False
                else:
                    if st.st_uid not in trusted_ancestor_uids:
                        return False
                    group_or_other_writable = bool(st.st_mode & 0o022)
                    sticky_root = bool(st.st_mode & stat.S_ISVTX) and st.st_uid == 0
                    if group_or_other_writable and not sticky_root:
                        return False
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        return target_exists or allow_missing
    except OSError:
        return False


def _ensure_private_dir(path: str) -> bool:
    """Create missing path components with ``0o700`` on POSIX without mutating existing dirs
    or process umask, refusing to follow symlinks or descend through untrusted parents."""
    try:
        target = os.path.abspath(os.fspath(path))
        if os.name != "posix":
            os.makedirs(target, exist_ok=True)
            return _is_trusted_dir(target, allow_missing=False)
        # Fail closed BEFORE creating any directory so we never follow a symlinked parent.
        if not _is_trusted_dir(target, allow_missing=True):
            return False
        chain: list[str] = []
        current = target
        while True:
            chain.append(current)
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        for directory in reversed(chain):
            try:
                os.mkdir(directory, 0o700)
            except FileExistsError:
                st = os.lstat(directory)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    return False
        return _is_trusted_dir(target, allow_missing=False)
    except OSError:
        return False


def ensure_persistent_cache_env(
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Pin persistent ``TORCHINDUCTOR_CACHE_DIR`` and ``TRITON_CACHE_DIR`` before ``import torch``.

    Respects any non-empty value already set in ``env`` (defaulting to ``os.environ``), and
    returns the active ``{var: path}`` mapping so callers (such as ``launch.playing()``) can
    propagate it across Harbor/harness ``TMPDIR`` overrides. Never imports PyTorch or Triton.
    """
    target_env = os.environ if env is None else env
    resolved: dict[str, str] = {}
    existing_inductor = target_env.get("TORCHINDUCTOR_CACHE_DIR", "").strip()
    existing_triton = target_env.get("TRITON_CACHE_DIR", "").strip()
    if existing_inductor:
        resolved["TORCHINDUCTOR_CACHE_DIR"] = existing_inductor
    if existing_triton:
        resolved["TRITON_CACHE_DIR"] = existing_triton

    if not is_enabled():
        return resolved

    base = _default_actuator_cache_base()
    if base is None:
        return resolved
    _harden_default_cache_base(base)
    if not _is_trusted_dir(base, allow_missing=True):
        return resolved

    defaults = (
        ("TORCHINDUCTOR_CACHE_DIR", os.path.join(base, "inductor")),
        ("TRITON_CACHE_DIR", os.path.join(base, "triton")),
    )
    for var_name, default_path in defaults:
        if var_name in resolved:
            continue
        if _ensure_private_dir(default_path):
            target_env.setdefault(var_name, default_path)
            if not target_env.get(var_name, "").strip():
                target_env[var_name] = default_path
            resolved[var_name] = target_env[var_name]
    return resolved


def _supported() -> bool:
    try:
        import torch

        return callable(getattr(torch.compiler, "save_cache_artifacts", None)) and callable(
            getattr(torch.compiler, "load_cache_artifacts", None)
        )
    except Exception:  # noqa: BLE001
        return False


def _environment_fingerprint() -> dict[str, Any]:
    """Strict runtime & hardware dimensions — any change isolates the cache key."""
    fp: dict[str, Any] = {
        "format": _FORMAT_VERSION,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": None,
        "cuda": None,
        "hip": None,
        "triton": None,
        "transformers": None,
        "actuator": None,
        "gpu_name": None,
        "gpu_sm": None,
        "gpu_arch": None,
        "xpu_name": None,
    }
    try:
        import torch

        fp["torch"] = str(torch.__version__)
        fp["cuda"] = str(getattr(torch.version, "cuda", None))
        fp["hip"] = str(getattr(torch.version, "hip", None))
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            fp["gpu_name"] = torch.cuda.get_device_name(dev)
            major, minor = torch.cuda.get_device_capability(dev)
            fp["gpu_sm"] = f"sm_{major}{minor}"
            if getattr(torch.version, "hip", None):
                fp["gpu_arch"] = getattr(
                    torch.cuda.get_device_properties(dev), "gcnArchName", None
                )
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            fp["xpu_name"] = torch.xpu.get_device_name(torch.xpu.current_device())
    except Exception:  # noqa: BLE001
        pass
    try:
        import triton

        fp["triton"] = str(getattr(triton, "__version__", None))
    except Exception:  # noqa: BLE001
        pass
    try:
        import transformers

        fp["transformers"] = str(getattr(transformers, "__version__", None))
    except Exception:  # noqa: BLE001
        pass
    try:
        from actuator import __version__ as actuator_version

        fp["actuator"] = str(actuator_version)
    except Exception:  # noqa: BLE001
        pass
    return fp


def _canonical_entry(model_type: str, compile_options: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model_type": str(model_type),
        "compile_options": {str(k): compile_options[k] for k in sorted(compile_options)},
    }


def _record_entry(entry: dict[str, Any]) -> None:
    if entry in _STATE["entries"]:
        return
    _STATE["entries"] = sorted(
        [*_STATE["entries"], entry],
        key=lambda item: json.dumps(item, sort_keys=True, default=str),
    )


def _compute_entry_key(env_fp: Mapping[str, Any], entry: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {"env": env_fp, "entries": [entry]},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _key_paths(key: str) -> tuple[str | None, str | None]:
    root = _cache_root()
    if root is None:
        return None, None
    if not _is_trusted_dir(root, allow_missing=True):
        _log("cache root failed trust check; skipping")
        return None, None
    key_dir = os.path.join(root, key)
    if not _is_trusted_dir(key_dir, allow_missing=True):
        _log("cache directory failed trust check; skipping")
        return None, None
    return key_dir, os.path.join(key_dir, _MANIFEST_FILENAME)


def _read_trusted_file(path: str, *, binary: bool = False) -> bytes | str | None:
    """Open and read ``path`` fail-closed on POSIX (no symlinks, FIFOs, foreign owners, or
    group/world-writable modes)."""
    mode = "rb" if binary else "r"
    if os.name != "posix":
        try:
            with open(path, mode, encoding=None if binary else "utf-8") as handle:
                return handle.read()
        except OSError:
            return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or (st.st_mode & 0o022):
            return None
        with os.fdopen(fd, mode, encoding=None if binary else "utf-8") as handle:
            fd = -1
            return handle.read()
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _read_disk_bundle(
    key_dir: str, manifest_path: str
) -> tuple[dict[str, Any] | None, bytes | None]:
    """Read and SHA-256 verify the ``(manifest, bundle_bytes)`` pair under ``key_dir``."""
    try:
        raw_manifest = _read_trusted_file(manifest_path, binary=False)
        if not isinstance(raw_manifest, str):
            return None, None
        manifest = json.loads(raw_manifest)
        if not isinstance(manifest, dict) or manifest.get("format") != _FORMAT_VERSION:
            return None, None
        bundle_name = os.path.basename(str(manifest.get("bundle", "")))
        if not bundle_name:
            return None, None
        raw_bundle = _read_trusted_file(os.path.join(key_dir, bundle_name), binary=True)
        if not isinstance(raw_bundle, bytes):
            return None, None
        if manifest.get("sha256") != hashlib.sha256(raw_bundle).hexdigest():
            return None, None
        return manifest, raw_bundle
    except Exception:  # noqa: BLE001
        return None, None


def _artifact_id(
    artifact: Any, key_only_kinds: frozenset[str] = _SINGLE_ENTRY_ARTIFACT_KINDS
) -> tuple[Any, ...]:
    kind = type(artifact).__name__
    art_type = getattr(artifact, "type", None)
    if kind == "CacheArtifact" and hasattr(art_type, "name"):
        kind = str(art_type.name)
    key = getattr(artifact, "key", None)
    if key is None:
        return (kind, artifact)
    if kind in key_only_kinds:
        return (kind, key)
    content = getattr(artifact, "content", None)
    if isinstance(content, (bytes, bytearray, memoryview)):
        return (kind, key, hashlib.sha256(content).hexdigest())
    return (kind, key, artifact)


def _merge_disk_artifacts(data: bytes) -> set[tuple[Any, ...]] | None:
    """Fold on-disk artifacts into ``CacheArtifactManager`` so saves preserve the union."""
    try:
        from torch.compiler._cache import CacheArtifactManager

        artifacts = CacheArtifactManager.deserialize(data)
        if not artifacts:
            return None
        disk_ids: set[tuple[Any, ...]] = set()
        seen_ids = {_artifact_id(a) for a in list(CacheArtifactManager._seen_artifacts)}
        merged = 0
        for art_type, items in list(artifacts.items()):
            for artifact in list(items):
                ident = _artifact_id(artifact)
                disk_ids.add(_artifact_id(artifact, _RETIMED_ARTIFACT_KINDS))
                if ident in seen_ids:
                    continue
                seen_ids.add(ident)
                CacheArtifactManager._new_cache_artifacts[art_type].append(artifact)
                CacheArtifactManager._seen_artifacts.add(artifact)
                merged += 1
        if merged:
            _log(f"merged {merged} existing artifact(s) into union bundle")
        return disk_ids
    except Exception as exc:  # noqa: BLE001
        _log(f"artifact union merge skipped ({exc})")
        return None


def _requeue_seen_artifacts() -> None:
    """Ensure every artifact recorded in this process is queued for serialization."""
    try:
        from torch.compiler._cache import CacheArtifactManager

        recorded = list(CacheArtifactManager._seen_artifacts)
        grouped: dict[Any, list[Any]] = {}
        for artifact in recorded:
            grouped.setdefault(artifact.type(), []).append(artifact)
        CacheArtifactManager._serializer.clear()
        CacheArtifactManager._cache_info.clear()
        CacheArtifactManager._new_cache_artifacts.clear()
        for art_type, items in grouped.items():
            CacheArtifactManager._new_cache_artifacts[art_type] = items
    except Exception as exc:  # noqa: BLE001
        _log(f"artifact requeue skipped ({exc})")


def _recorded_ids() -> set[tuple[Any, ...]] | None:
    try:
        from torch.compiler._cache import CacheArtifactManager

        return {
            _artifact_id(a, _RETIMED_ARTIFACT_KINDS)
            for a in list(CacheArtifactManager._seen_artifacts)
        }
    except Exception:  # noqa: BLE001
        return None


@contextlib.contextmanager
def _dynamo_compile_lock(timeout: float = _COMPILE_LOCK_TIMEOUT_S) -> Iterator[None]:
    try:
        from torch._dynamo.convert_frame import compile_lock
    except Exception:  # noqa: BLE001
        compile_lock = None
    acquired = compile_lock is not None and compile_lock.acquire(timeout=timeout)
    try:
        yield
    finally:
        if acquired and compile_lock is not None:
            compile_lock.release()


def _locking_unsupported(exc: BaseException) -> bool:
    if isinstance(exc, (ImportError, NotImplementedError)):
        return True
    unsupported = {
        getattr(errno, name)
        for name in ("ENOSYS", "ENOLCK", "EOPNOTSUPP", "ENOTSUP")
        if hasattr(errno, name)
    }
    return isinstance(exc, OSError) and exc.errno in unsupported


def _open_trusted_lock_fd(path: str) -> int | None:
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            os.close(fd)
            return None
        if os.name == "posix" and (st.st_uid != os.geteuid() or (st.st_mode & 0o022)):
            os.close(fd)
            return None
        return fd
    except OSError:
        os.close(fd)
        return None


@contextlib.contextmanager
def _bounded_key_lock(key_dir: str, timeout: float = _LOCK_TIMEOUT_S) -> Iterator[bool]:
    """Serialize writers per cache key using a bounded OS lock (stdlib ``fcntl.flock`` on POSIX).

    Yields ``True`` when the caller may proceed with saving (including on filesystems where OS
    locking is unsupported, since writes are content-addressed + atomic ``os.replace``), and
    ``False`` when the lock file is untrusted or timed out.
    """
    if os.name != "posix":
        yield True
        return
    import fcntl

    lock_path = os.path.join(key_dir, _LOCK_FILENAME)
    fd = _open_trusted_lock_fd(lock_path)
    if fd is None:
        _log("lock file failed trust check; skipping save")
        yield False
        return
    locked = False
    may_save = False
    deadline = time.monotonic() + max(0.0, timeout)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                may_save = True
                break
            except OSError as exc:
                if _locking_unsupported(exc):
                    _log(f"OS flock unsupported ({exc!r}); saving unlocked")
                    may_save = True
                    break
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    _log(f"lock acquire failed ({exc!r}); skipping save")
                    may_save = False
                    break
                if time.monotonic() >= deadline:
                    _log("lock acquire timed out; skipping save")
                    may_save = False
                    break
                time.sleep(_LOCK_POLL_S)
        yield may_save
    finally:
        if locked:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)


def has_cached_bundle(
    model_type: str,
    compile_options: Mapping[str, Any] | None = None,
) -> bool:
    """Read-only probe of whether a trusted, SHA-256-verified compile bundle already exists on
    disk for ``(model_type, compile_options)`` in this environment. Does not mutate cache state
    or register ``atexit`` handlers."""
    if not is_enabled() or not _supported():
        return False
    try:
        entry = _canonical_entry(model_type, compile_options or {})
        env_fp = _environment_fingerprint()
        key = _compute_entry_key(env_fp, entry)
        key_dir, manifest_path = _key_paths(key)
        if key_dir is None or manifest_path is None:
            return False
        if not _is_trusted_dir(key_dir, allow_missing=False):
            return False
        manifest, data = _read_disk_bundle(key_dir, manifest_path)
        return manifest is not None and data is not None
    except Exception:  # noqa: BLE001
        return False


def load(
    model_type: str,
    compile_options: Mapping[str, Any] | None = None,
) -> bool:
    """Pre-load persisted compile artifacts before the first ``@torch.compile`` call.

    Each ``(model_type, compile_options)`` region is tracked under its own isolated key so
    loading a second region (e.g. ``sink_flex_attention`` after ``decoder_layer``, or a second
    trainer in the same process) never clobbers earlier keys on ``atexit`` save. Arms ``atexit``
    persistence for this process. Never raises; returns ``True`` on cache hit.
    """
    if not is_enabled() or not _supported():
        return False
    try:
        entry = _canonical_entry(model_type, compile_options or {})
        env_fp = _environment_fingerprint()
        key = _compute_entry_key(env_fp, entry)
        _STATE["loaded_key"] = key
        key_dir, manifest_path = _key_paths(key)
        if key_dir is None or manifest_path is None:
            _STATE["hit"] = False
            return False

        _record_entry(entry)
        regions: dict[str, dict[str, Any]] = _STATE["regions"]
        existing_region = regions.get(key)
        _STATE["armed"] = True
        _STATE["loaded_key"] = key
        if not _STATE["atexit_registered"]:
            atexit.register(save)
            _STATE["atexit_registered"] = True

        if existing_region is not None and existing_region.get("hit"):
            _STATE["hit"] = True
            return True

        regions[key] = {"entry": entry, "hit": False}
        _STATE["hit"] = False

        if not _is_trusted_dir(key_dir, allow_missing=False):
            _log(f"cache miss for key {key} (will compile and persist on exit)")
            return False

        manifest, data = _read_disk_bundle(key_dir, manifest_path)
        if manifest is None and os.path.exists(manifest_path):
            manifest, data = _read_disk_bundle(key_dir, manifest_path)
        if manifest is None or data is None:
            _log(f"no valid bundle for key {key}")
            return False

        import torch

        info = torch.compiler.load_cache_artifacts(data)
        if info is None:
            _log("torch.compiler.load_cache_artifacts returned None")
            return False
        regions[key]["hit"] = True
        _STATE["hit"] = True
        _log(f"loaded bundle {key} ({len(data)} bytes)")
        return True
    except Exception as exc:  # noqa: BLE001
        _log(f"load failed ({exc}); falling back to local compile")
        return False


def _write_atomic(path: str, payload: bytes | str, *, binary: bool) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    mode = "wb" if binary else "w"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    created = False
    try:
        fd = os.open(tmp_path, flags, 0o600)
        created = True
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, mode, encoding=None if binary else "utf-8") as handle:
            fd = -1
            handle.write(payload)
        os.replace(tmp_path, path)
        created = False
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        if created:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _snapshot_seen_artifacts() -> list[Any] | None:
    try:
        from torch.compiler._cache import CacheArtifactManager

        return list(CacheArtifactManager._seen_artifacts)
    except Exception:  # noqa: BLE001
        return None


def _restore_seen_artifacts(snapshot: list[Any] | None) -> None:
    if snapshot is None:
        return
    try:
        from torch.compiler._cache import CacheArtifactManager

        CacheArtifactManager._seen_artifacts.clear()
        CacheArtifactManager._seen_artifacts.update(snapshot)
    except Exception:  # noqa: BLE001
        pass


def save(key: str | None = None) -> bool:
    """Persist recorded compile artifacts as a union with any existing on-disk bundle for every
    loaded region key (or a specific ``key`` when provided).

    Runs automatically via ``atexit`` once :func:`load` has armed the cache; may also be invoked
    explicitly. Never raises; returns ``True`` when at least one new bundle was written.
    """
    if not (_STATE["armed"] and is_enabled() and _supported()):
        return False
    if os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) != "0":
        return False
    regions: dict[str, dict[str, Any]] = _STATE["regions"]
    if key is not None:
        info = regions.get(key)
        targets = [(key, info)] if info is not None else []
    else:
        targets = list(regions.items())
    if not targets:
        return False
    try:
        import torch

        any_saved = False
        base_seen = _snapshot_seen_artifacts() if len(targets) > 1 else None
        try:
            for target_key, info in targets:
                if base_seen is not None:
                    _restore_seen_artifacts(base_seen)
                key_dir, manifest_path = _key_paths(target_key)
                if key_dir is None or manifest_path is None:
                    continue
                if not _ensure_private_dir(key_dir):
                    _log(f"cache directory failed trust check on save for {target_key}; skipping")
                    continue
                with _bounded_key_lock(key_dir) as may_save:
                    if not may_save:
                        continue
                    if _save_locked(
                        torch,
                        target_key,
                        key_dir,
                        manifest_path,
                        entry=info["entry"],
                    ):
                        any_saved = True
        finally:
            if base_seen is not None:
                _restore_seen_artifacts(base_seen)
        return any_saved
    except Exception as exc:  # noqa: BLE001
        _log(f"save failed ({exc})")
        return False


def _save_locked(
    torch: Any,
    key: str,
    key_dir: str,
    manifest_path: str,
    *,
    entry: Mapping[str, Any] | None = None,
) -> bool:
    _, existing = _read_disk_bundle(key_dir, manifest_path)
    with _dynamo_compile_lock():
        disk_ids = _merge_disk_artifacts(existing) if existing is not None else None
        _requeue_seen_artifacts()
        result = torch.compiler.save_cache_artifacts()
    if not result or not result[0]:
        _log("nothing to save (no recorded compile artifacts)")
        return False
    data: bytes = result[0]
    digest = hashlib.sha256(data).hexdigest()
    if existing is not None and hashlib.sha256(existing).hexdigest() == digest:
        _log("bundle digest unchanged; skipping save")
        return False
    if disk_ids is not None:
        recorded = _recorded_ids()
        if recorded is not None and recorded <= disk_ids:
            _log("existing bundle already covers all recorded artifacts; skipping save")
            return False

    bundle_name = f"{_BUNDLE_PREFIX}{digest[:16]}{_BUNDLE_SUFFIX}"
    bundle_path = os.path.join(key_dir, bundle_name)
    if _read_trusted_file(bundle_path, binary=True) is None:
        _write_atomic(bundle_path, data, binary=True)

    manifest_entries = [dict(entry)] if entry is not None else list(_STATE["entries"])
    manifest = {
        "format": _FORMAT_VERSION,
        "key": key,
        "created": time.time(),
        "bytes": len(data),
        "sha256": digest,
        "bundle": bundle_name,
        "env": _environment_fingerprint(),
        "entries": manifest_entries,
    }
    _write_atomic(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True, default=str),
        binary=False,
    )
    _log(f"saved bundle {key} ({len(data)} bytes)")

    try:
        names = os.listdir(key_dir)
    except OSError:
        names = []
    now = time.time()
    for name in names:
        if name == bundle_name:
            continue
        is_old_bundle = name.startswith(_BUNDLE_PREFIX) and name.endswith(_BUNDLE_SUFFIX)
        is_tmp = ".bin.tmp." in name or ".json.tmp." in name
        if is_old_bundle:
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(key_dir, name))
        elif is_tmp:
            tmp_candidate = os.path.join(key_dir, name)
            with contextlib.suppress(OSError):
                st = os.lstat(tmp_candidate)
                if now - st.st_mtime > _TMP_SWEEP_GRACE_S:
                    os.unlink(tmp_candidate)
    return True


def status(key: str | None = None) -> dict[str, Any]:
    """JSON-serializable status snapshot for receipts and diagnostics."""
    regions: dict[str, dict[str, Any]] = _STATE["regions"]
    selected_key = key if key is not None else _STATE["loaded_key"]
    region_info = regions.get(selected_key) if selected_key is not None else None
    hit = bool(region_info["hit"]) if region_info is not None else bool(_STATE["hit"])
    return {
        "enabled": is_enabled(),
        "supported": _supported(),
        "armed": bool(_STATE["armed"]),
        "hit": hit,
        "key": selected_key,
        "keys": list(regions.keys()),
        "root": _cache_root(),
    }
