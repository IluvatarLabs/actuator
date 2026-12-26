"""Fail-closed POSIX security tests for executable compile-artifact caching (``compile_cache.py``)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.adapters.trl.fastpath import compile_cache
from actuator.runtime import launch


def test_compile_cache_posix_trust_symlinks_sticky_and_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ACTUATOR_COMPILE_CACHE", raising=False)
    if os.name == "posix":
        assert compile_cache.is_enabled() is True
    monkeypatch.setenv("ACTUATOR_COMPILE_CACHE", "0")
    assert compile_cache.is_enabled() is False
    monkeypatch.setenv("ACTUATOR_COMPILE_CACHE", "1")
    assert compile_cache.is_enabled() is True

    if os.name != "posix":
        pytest.skip("POSIX trust checks apply to POSIX filesystems")

    safe_parent = tmp_path / "safe"
    os.mkdir(safe_parent, 0o700)
    assert compile_cache._is_trusted_dir(str(safe_parent), allow_missing=False) is True

    for name, mode in (
        ("group_writable", 0o770),
        ("sticky_world", 0o1777),
        ("sticky_group", 0o1770),
    ):
        d = safe_parent / name
        os.mkdir(d, 0o700)
        os.chmod(d, mode)
        assert compile_cache._is_trusted_dir(str(d), allow_missing=False) is False
    monkeypatch.setenv(compile_cache.CACHE_DIR_ENV, str(safe_parent / "sticky_world"))
    assert compile_cache._key_paths("deadbeef") == (None, None)

    real_root = safe_parent / "real_root"
    os.mkdir(real_root, 0o700)
    link_root = safe_parent / "link_root"
    os.symlink(real_root, link_root)
    monkeypatch.setenv(compile_cache.CACHE_DIR_ENV, str(link_root))
    assert compile_cache._cache_root() == os.path.abspath(str(link_root))
    assert compile_cache._key_paths("deadbeef") == (None, None)

    fake_home = safe_parent / "home"
    os.mkdir(fake_home, 0o700)
    os.mkdir(fake_home / ".cache", 0o700)
    victim = safe_parent / "victim_dir"
    os.mkdir(victim, 0o700)
    os.symlink(victim, fake_home / ".cache" / "actuator")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv(compile_cache.CACHE_DIR_ENV, raising=False)
    assert compile_cache._key_paths("deadbeef") == (None, None)
    env_out: dict[str, str] = {}
    compile_cache.ensure_persistent_cache_env(env_out)
    assert "TORCHINDUCTOR_CACHE_DIR" not in env_out and "TRITON_CACHE_DIR" not in env_out
    assert not (victim / "inductor").exists() and not (victim / "triton").exists()

    os.unlink(fake_home / ".cache" / "actuator")
    os.mkdir(fake_home / ".cache" / "actuator", 0o700)
    for sub in ("compile_cache", "inductor", "triton"):
        os.symlink(victim, fake_home / ".cache" / "actuator" / sub)
    assert compile_cache._key_paths("deadbeef") == (None, None)
    env_out2: dict[str, str] = {}
    compile_cache.ensure_persistent_cache_env(env_out2)
    assert "TORCHINDUCTOR_CACHE_DIR" not in env_out2 and "TRITON_CACHE_DIR" not in env_out2

    orig_lstat = os.lstat
    foreign_uid = os.getuid() + 12345
    nested_target = real_root / "nested_key"
    os.mkdir(nested_target, 0o700)

    def _foreign_lstat(p: Any) -> Any:
        st = orig_lstat(p)
        if os.path.abspath(os.fspath(p)) == os.path.abspath(str(real_root)):
            return SimpleNamespace(st_mode=st.st_mode, st_uid=foreign_uid)
        return st

    monkeypatch.setattr(os, "lstat", _foreign_lstat)
    assert compile_cache._is_trusted_dir(str(nested_target), allow_missing=False) is False
    monkeypatch.setattr(os, "lstat", orig_lstat)
    assert compile_cache._is_trusted_dir(str(nested_target), allow_missing=False) is True

    payload = b"compiled-artifact-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    bundle_path = nested_target / f"bundle-{digest[:16]}.bin"
    compile_cache._write_atomic(str(bundle_path), payload, binary=True)
    assert stat.S_IMODE(os.lstat(bundle_path).st_mode) == 0o600
    manifest_path = nested_target / "manifest.json"
    compile_cache._write_atomic(
        str(manifest_path),
        json.dumps({"format": 1, "key": "abc", "sha256": digest, "bundle": bundle_path.name}),
        binary=False,
    )
    assert stat.S_IMODE(os.lstat(manifest_path).st_mode) == 0o600
    m, data = compile_cache._read_disk_bundle(str(nested_target), str(manifest_path))
    assert m is not None and data == payload

    os.chmod(bundle_path, 0o660)
    assert compile_cache._read_disk_bundle(str(nested_target), str(manifest_path)) == (None, None)
    os.chmod(bundle_path, 0o600)

    manifest_path.write_text(
        json.dumps({"format": 1, "key": "abc", "sha256": "0" * 64, "bundle": bundle_path.name}),
        encoding="utf-8",
    )
    assert compile_cache._read_disk_bundle(str(nested_target), str(manifest_path)) == (None, None)


def test_compile_cache_atomic_write_and_launch_playing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "posix":
        safe_dir = tmp_path / "atomic"
        os.mkdir(safe_dir, 0o700)
        seen_opens: list[tuple[str, int, int]] = []
        orig_open = os.open

        def _spy_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
            seen_opens.append((os.fspath(path), flags, mode))
            return orig_open(path, flags, mode, *args, **kwargs)

        monkeypatch.setattr(os, "open", _spy_open)
        target = safe_dir / "bundle.bin"
        compile_cache._write_atomic(str(target), b"hello-cache", binary=True)
        assert len(seen_opens) == 1
        tmp_name, flags, mode = seen_opens[0]
        assert ".tmp." in tmp_name and (flags & os.O_EXCL) != 0 and (flags & os.O_CREAT) != 0
        assert (flags & getattr(os, "O_NOFOLLOW", 0)) == getattr(os, "O_NOFOLLOW", 0)
        assert mode == 0o600 and target.read_bytes() == b"hello-cache"

    ind_dir = str(tmp_path / "inductor_persist")
    tri_dir = str(tmp_path / "triton_persist")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", ind_dir)
    monkeypatch.setenv("TRITON_CACHE_DIR", tri_dir)
    task_dir = tmp_path / "harbor_task_tmp"
    task_dir.mkdir()
    launch._TASKS.append(task_dir)
    try:
        env_extra = launch.playing()
        assert env_extra["TMPDIR"] == str(task_dir)
        assert env_extra["TORCHINDUCTOR_CACHE_DIR"] == ind_dir
        assert env_extra["TRITON_CACHE_DIR"] == tri_dir
    finally:
        launch._TASKS.remove(task_dir)
