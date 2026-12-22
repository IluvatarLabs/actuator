"""Pinned llama.cpp GGUF tools refuse tampered files on disk and archive path escapes without
mocking internal manifests or downloaders."""

from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from actuator.actuators import _gguf_tools


def test_tampered_tools_on_disk_are_refused_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any altered or unexpected file in ``convert/`` (or ``bin/``) fails the real pinned manifest
    check and causes ``ensure_tools`` to refuse loudly in offline mode instead of running it."""
    prefix = tmp_path / "venv"
    root = prefix / "llama.cpp"
    (root / "convert").mkdir(parents=True)
    (root / "convert" / "convert_hf_to_gguf.py").write_bytes(b"# tampered\n")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("ACTUATOR_OFFLINE", "1")

    assert _gguf_tools._mismatch(root, "convert") is not None
    with pytest.raises(OSError):
        _gguf_tools.ensure_tools(need_quantize=False, need_converter=True, asked=True)

    if _gguf_tools.tools_published():
        (root / "bin").mkdir(parents=True)
        (root / "bin" / "llama-quantize").write_bytes(b"tampered-binary")
        assert _gguf_tools._mismatch(root, "bin") is not None
        with pytest.raises(OSError):
            _gguf_tools.ensure_tools(need_quantize=True, need_converter=False, asked=True)


def test_archive_extractors_refuse_path_traversal_and_symlink_escapes(tmp_path: Path) -> None:
    """Both tar.gz and zip extractors reject ``..`` traversal, absolute paths, and symlinks."""
    dest = tmp_path / "extract"
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as bundle:
        info = tarfile.TarInfo(name="pkg/../../escaped.txt")
        info.size = 4
        bundle.addfile(info, io.BytesIO(b"nope"))
    with pytest.raises(OSError):
        _gguf_tools._extract_stripped(evil_tar, dest)
    assert not (tmp_path / "escaped.txt").exists()

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as bundle:
        bundle.writestr("pkg/../../zip_escaped.txt", b"nope")
    with pytest.raises(OSError):
        _gguf_tools._extract_stripped(evil_zip, dest)
    assert not (tmp_path / "zip_escaped.txt").exists()

    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as bundle:
        zi = zipfile.ZipInfo("pkg/link")
        zi.external_attr = 0o120777 << 16
        bundle.writestr(zi, "../outside")
    with pytest.raises(OSError):
        _gguf_tools._extract_stripped(sym_zip, dest)
