"""Compiled graphs kept between runs, in directories nobody else can write to.

What is stored here is code that later runs execute, so every path fails closed.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import os
import secrets
import stat
import sys
from collections.abc import Mapping, MutableMapping
from importlib import metadata
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_ENABLE_ENV = "ACTUATOR_COMPILE_CACHE"
CACHE_DIR_ENV = "ACTUATOR_COMPILE_CACHE_DIR"
_TORCH_CACHES = {"TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton"}
_FORMAT_VERSION = 1
_FAILURES = (OSError, ValueError, RuntimeError, ImportError)

_ARMED: dict[str, dict[str, Any]] = {}
"""The entry of every key this process loads and saves under."""
_LOADED: set[tuple[str, str]] = set()
"""Kind and key of every artifact that came from disk."""


def is_enabled() -> bool:
    asked = os.environ.get(CACHE_ENABLE_ENV, "").strip().lower()
    if asked in ("0", "off", "false", "no", "1", "on", "true", "yes"):
        return asked in ("1", "on", "true", "yes")
    return os.name == "posix"


# --- Directories and files only this user can change ---


def _default_base() -> str | None:
    home = os.path.expanduser("~")
    return (
        os.path.join(os.path.abspath(home), ".cache", "actuator") if os.path.isdir(home) else None
    )


def _is_trusted_dir(path: str, *, allow_missing: bool = True) -> bool:
    """A real directory of this user's that nobody else can change, there or from above."""
    target = Path(os.path.abspath(path))
    for place in (target, *target.parents):
        try:
            info = os.lstat(place)
        except FileNotFoundError:
            if place == target and not allow_missing:
                return False
            continue
        except OSError:
            return False
        if not stat.S_ISDIR(info.st_mode):
            return False
        if os.name != "posix":
            return True
        shared = info.st_mode & 0o022
        if place == target:
            safe = info.st_uid == os.geteuid() and not shared
        else:
            sticky = info.st_uid == 0 and info.st_mode & stat.S_ISVTX
            owned = info.st_uid in (0, os.getuid(), os.geteuid())
            safe = owned and (not shared or sticky)
        if not safe:
            return False
    return True


def _ensure_private_dir(path: str) -> bool:
    if not _is_trusted_dir(path):
        return False
    with contextlib.suppress(OSError):
        missing = [place for place in (Path(path), *Path(path).parents) if not place.exists()]
        for place in reversed(missing):
            place.mkdir(mode=0o700, exist_ok=True)
    return _is_trusted_dir(path, allow_missing=False)


def _close_to_group(base: str) -> None:
    """Take back the group's write access that a ``umask`` of 002 left on our own directory."""
    if os.name != "posix" or not _is_trusted_dir(os.path.dirname(base), allow_missing=False):
        return
    with contextlib.suppress(OSError):
        info = os.lstat(base)
        ours = stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
        if ours and info.st_mode & 0o020 and not info.st_mode & (stat.S_ISVTX | 0o002):
            os.chmod(base, stat.S_IMODE(info.st_mode) & ~0o022)


def ensure_persistent_cache_env(env: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Point torch's and Triton's own caches at a lasting place, before torch is imported."""
    env = os.environ if env is None else env
    chosen = {name: env[name].strip() for name in _TORCH_CACHES if env.get(name, "").strip()}
    base = _default_base()
    if not is_enabled() or base is None:
        return chosen
    _close_to_group(base)
    for name, folder in _TORCH_CACHES.items():
        path = os.path.join(base, folder)
        if name not in chosen and _ensure_private_dir(path):
            chosen[name] = env[name] = path
    return chosen


def _cache_root() -> str | None:
    override = os.path.expanduser(os.environ.get(CACHE_DIR_ENV, "").strip())
    if override:
        return None if override.startswith("~") else os.path.abspath(override)
    base = _default_base()
    if base is None:
        return None
    _close_to_group(base)
    return os.path.join(base, "compile_cache")


def _key_paths(key: str) -> tuple[str | None, str | None]:
    root = _cache_root()
    folder = None if root is None else os.path.join(root, key)
    if folder is None or not (_is_trusted_dir(root) and _is_trusted_dir(folder)):
        return None, None
    return folder, os.path.join(folder, "manifest.json")


def _write_atomic(path: str, payload: bytes | str, *, binary: bool) -> None:
    staged = f"{path}.tmp.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        with open(staged, "wb", opener=lambda name, _: os.open(name, flags, 0o600)) as handle:
            handle.write(payload if binary else payload.encode())
        os.replace(staged, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(staged)


def _read_trusted_file(path: str) -> bytes | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as handle:
            info = os.fstat(handle.fileno())
            private = os.name != "posix" or (
                info.st_uid == os.geteuid() and not info.st_mode & 0o022
            )
            return handle.read() if private and stat.S_ISREG(info.st_mode) else None
    except OSError:
        return None


# --- Bundles of compiled graphs ---


def _read_disk_bundle(
    folder: str, manifest_path: str
) -> tuple[dict[str, Any] | None, bytes | None]:
    with contextlib.suppress(ValueError, KeyError, TypeError):
        manifest = json.loads(_read_trusted_file(manifest_path) or b"{}")
        data = _read_trusted_file(os.path.join(folder, os.path.basename(manifest["bundle"])))
        intact = data is not None and hashlib.sha256(data).hexdigest() == manifest["sha256"]
        if intact and manifest["format"] == _FORMAT_VERSION:
            return manifest, data
    return None, None


def _bundles(key: str) -> list[bytes]:
    folder, _ = _key_paths(key)
    if folder is None or not _is_trusted_dir(folder, allow_missing=False):
        return []
    found = [_read_disk_bundle(folder, str(path))[1] for path in Path(folder).glob("*.json")]
    return [data for data in found if data is not None]


def _entry(model_type: str, options: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The key a graph is stored under, and all that went into it."""
    import torch

    entry = {"python": sys.version_info[:2], "model_type": model_type, "options": dict(options)}
    for package in ("torch", "triton", "transformers", "actuator-train"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            entry[package] = metadata.version(package)
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        entry["gpu"] = [properties.name, properties.major, properties.minor]
        entry["cuda"] = [torch.version.cuda, torch.version.hip]
    text = json.dumps(entry, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:32], entry


def has_cached_bundle(model_type: str, options: Mapping[str, Any]) -> bool:
    return is_enabled() and bool(_bundles(_entry(model_type, options)[0]))


def load(model_type: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Load the graphs of earlier runs like this one, and save this run's own when it ends."""
    if not is_enabled():
        return {"enabled": False, "hit": False, "key": None}
    import torch

    key, entry = _entry(model_type, options)
    if not _ARMED:
        atexit.register(save)
    _ARMED[key] = entry
    hit = False
    try:
        for data in _bundles(key):
            info = torch.compiler.load_cache_artifacts(data)
            if info is not None:
                hit = True
                _LOADED.update(
                    (kind, name) for kind, names in info.artifacts.items() for name in names
                )
    except _FAILURES as error:
        logger.debug("compiled graphs could not be loaded and are compiled again: %s", error)
    return {"enabled": True, "hit": hit, "key": key}


def save() -> bool:
    """Keep the graphs this process compiled, if it compiled any that were not on disk."""
    if not _ARMED or os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) != "0":
        return False
    import torch

    saved = False
    try:
        data, info = torch.compiler.save_cache_artifacts() or (None, None)
        if data is None or _LOADED.issuperset(
            (kind, name) for kind, names in info.artifacts.items() for name in names
        ):
            return False
        digest = hashlib.sha256(data).hexdigest()
        for key, entry in _ARMED.items():
            folder, _ = _key_paths(key)
            if folder is None or not _ensure_private_dir(folder):
                continue
            manifest = {
                "format": _FORMAT_VERSION,
                "key": key,
                "sha256": digest,
                "bundle": f"bundle-{digest[:16]}.bin",
                "entry": entry,
            }
            path = os.path.join(folder, digest[:16])
            _write_atomic(os.path.join(folder, manifest["bundle"]), data, binary=True)
            _write_atomic(f"{path}.json", json.dumps(manifest, indent=2, default=str), binary=False)
            saved = True
    except _FAILURES as error:
        logger.debug("compiled graphs could not be saved: %s", error)
    return saved
