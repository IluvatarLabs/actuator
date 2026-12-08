"""A llama.cpp tool Actuator downloads and then runs is installed only when its bytes match its
pinned hash: a tampered download would run as the person."""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
from pathlib import Path

import pytest

from actuator.actuators import _gguf_tools


def _make_archive(dest: Path, files: dict[str, bytes]) -> tuple[str, str]:
    """Write a stripped-top-folder tar.gz archive and return ``(archive_sha256, manifest)``."""
    manifest_lines: list[str] = []
    with tarfile.open(dest, "w:gz") as bundle:
        for rel, data in sorted(files.items()):
            info = tarfile.TarInfo(name=f"llama-pkg/{rel}")
            info.size = len(data)
            info.mode = 0o755
            bundle.addfile(info, io.BytesIO(data))
            manifest_lines.append(f"{hashlib.sha256(data).hexdigest()} {len(data)} {rel}")
    archive_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return archive_sha, "\n".join(manifest_lines) + "\n"


def test_ensure_tools_and_install_verify_sha256_and_reject_tampered_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "venv"
    prefix.mkdir()
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("ACTUATOR_OFFLINE", raising=False)
    monkeypatch.delenv("ACTUATOR_NO_AUTO_INSTALL_TOOLS", raising=False)

    quant_bytes = b"#!/bin/sh\necho usage: llama-quantize\n"
    conv_bytes = b"# verified converter\n"
    archive_path = tmp_path / "llama-test.tar.gz"
    archive_sha, bin_manifest = _make_archive(archive_path, {"llama-quantize": quant_bytes})
    conv_blob = _gguf_tools._digest("convert", conv_bytes)

    monkeypatch.setattr(_gguf_tools, "_asset", lambda: ("llama-test.tar.gz", archive_sha))
    monkeypatch.setattr(_gguf_tools, "_BINARIES", {"llama-test.tar.gz": bin_manifest})
    monkeypatch.setattr(
        _gguf_tools, "_CONVERTER", f"{conv_blob} {len(conv_bytes)} convert_hf_to_gguf.py\n"
    )

    served: dict[str, bytes] = {
        f"{_gguf_tools._RELEASE}/llama-test.tar.gz": archive_path.read_bytes(),
        f"{_gguf_tools._RAW}/convert_hf_to_gguf.py": conv_bytes,
    }

    def fake_download(url: str, dest: Path) -> None:
        dest.write_bytes(served[url])

    monkeypatch.setattr(_gguf_tools, "_download", fake_download)

    # 1. Tampered binary archive fails SHA-256 check and leaves nothing installed.
    served[f"{_gguf_tools._RELEASE}/llama-test.tar.gz"] = b"tampered-archive-bytes"
    with pytest.raises(OSError):
        _gguf_tools.ensure_tools(need_quantize=True, need_converter=True, asked=True)
    assert not (prefix / "llama.cpp" / "bin").exists()

    # 2. Tampered converter file fails git-blob check and leaves nothing installed.
    served[f"{_gguf_tools._RELEASE}/llama-test.tar.gz"] = archive_path.read_bytes()
    served[f"{_gguf_tools._RAW}/convert_hf_to_gguf.py"] = b"# tampered converter\n"
    with pytest.raises(OSError):
        _gguf_tools.ensure_tools(need_quantize=True, need_converter=True, asked=True)
    assert not (prefix / "llama.cpp" / "convert").exists()

    # 3. Clean verified archive + converter succeeds via _install() (scripts/install.sh entrypoint).
    served[f"{_gguf_tools._RAW}/convert_hf_to_gguf.py"] = conv_bytes
    assert _gguf_tools._install() == 0
    assert (prefix / "llama.cpp" / "bin" / "llama-quantize").read_bytes() == quant_bytes
    assert (prefix / "llama.cpp" / "convert" / "convert_hf_to_gguf.py").read_bytes() == conv_bytes
