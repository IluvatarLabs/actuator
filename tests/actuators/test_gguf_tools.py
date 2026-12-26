"""Pinned llama.cpp GGUF tools refuse tampered files on disk without mocking internal manifests
or downloaders."""

from __future__ import annotations

import sys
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
        _gguf_tools.ensure_tools("convert", asked=True)

    if _gguf_tools.tools_published():
        (root / "bin").mkdir(parents=True)
        (root / "bin" / "llama-quantize").write_bytes(b"tampered-binary")
        assert _gguf_tools._mismatch(root, "bin") is not None
        with pytest.raises(OSError):
            _gguf_tools.ensure_tools("llama-quantize", asked=True)
