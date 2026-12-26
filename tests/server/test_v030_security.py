# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Chat steering confinement (symlinks & TOCTOU swap) and GGUF path/symlink refusal invariants."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from actuator.errors import ActuatorRefusal
from actuator.server import settings as server_settings
from actuator.server.api import create_app
from actuator.server.chat import ChatSession, _LoadedModel, validate_chat_steering
from actuator.server.jobs import (
    JobStore,
    _validate_gguf_file_arg,
    _validate_local_gguf_file,
    _validate_model_source,
    job_request,
)
from actuator.surgery.steer import STEERING_SCHEMA

TOKEN = "security-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def _write_steering_dir(folder: Path, *, schema: str = STEERING_SCHEMA) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "steering.safetensors").write_bytes(b"fake-safetensors")
    meta = {
        "schema": schema,
        "model": "org/tiny-model",
        "preset": "concise",
        "default_strength": 1.0,
        "layers": [0],
    }
    (folder / "steering.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def _assert_zero_torch(preloaded: bool, snippet: str) -> None:
    if not preloaded:
        assert "torch" not in sys.modules
        return
    repo = str(Path(__file__).resolve().parents[2])
    pp = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": f"{repo}{os.pathsep}{pp}" if pp else repo}
    proc = subprocess.run(
        [sys.executable, "-c", snippet], env=env, capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, f"zero-torch subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_chat_steering_stays_inside_the_runs_folder(tmp_path: Path, isolate_home: None) -> None:
    """Steering artifacts outside the runs folder (direct, dir symlink, or weights symlink) are refused."""
    torch_preloaded = "torch" in sys.modules
    server_settings.apply(None)
    store = JobStore(tmp_path / "jobs")
    try:
        model_dir = store.root / "model-run" / "model"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "max_position_embeddings": 2048}), encoding="utf-8"
        )
        outside_steer = _write_steering_dir(tmp_path / "outside-steer")

        escaping_dir_link = store.root / "symlink-escape-dir"
        os.symlink(outside_steer, escaping_dir_link)

        sneaky_dir = store.root / "sneaky-file-link"
        sneaky_dir.mkdir(parents=True)
        os.symlink(outside_steer / "steering.safetensors", sneaky_dir / "steering.safetensors")
        (sneaky_dir / "steering.json").write_text(
            (outside_steer / "steering.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

        client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
        base_payload = {
            "artifact": str(model_dir),
            "messages": [{"role": "user", "content": "Hello"}],
        }
        for endpoint in ("/v0/chat/stream", "/v0/chat/compare/stream"):
            for escaping in (outside_steer, escaping_dir_link, sneaky_dir):
                resp = client.post(
                    endpoint,
                    json={**base_payload, "steering": {"artifact": str(escaping), "strength": 1.0}},
                    headers=AUTH,
                )
                assert (
                    resp.status_code == 400 and resp.json()["error"]["code"] == "steering_invalid"
                )
        _assert_zero_torch(
            torch_preloaded,
            "import sys; from pathlib import Path; "
            "from actuator.errors import ActuatorRefusal; "
            "from actuator.server.chat import validate_chat_steering\n"
            f"for t in ({str(outside_steer)!r}, {str(escaping_dir_link)!r}, {str(sneaky_dir)!r}):\n"
            f"    try: validate_chat_steering({{'artifact': t, 'strength': 1.0}}, allowed_root=Path({str(store.root)!r}))\n"
            "    except ActuatorRefusal as exc: assert exc.code == 'steering_invalid'\n"
            "    else: raise AssertionError(t)\n"
            "assert 'torch' not in sys.modules\n",
        )
    finally:
        store.close()


def test_chat_steering_swap_after_validation_is_caught(tmp_path: Path, isolate_home: None) -> None:
    """A steering file swapped for an escaping symlink after validation is caught before opening."""
    torch_preloaded = "torch" in sys.modules
    server_settings.apply(None)
    store = JobStore(tmp_path / "jobs")
    try:
        outside_steer = _write_steering_dir(tmp_path / "toctou-outside")
        toctou_dir = _write_steering_dir(store.root / "toctou-steer")
        validated = validate_chat_steering(
            {"artifact": str(toctou_dir), "strength": 1.0}, allowed_root=store.root
        )
        assert validated is not None
        (toctou_dir / "steering.safetensors").unlink()
        os.symlink(outside_steer / "steering.safetensors", toctou_dir / "steering.safetensors")

        loaded = _LoadedModel(
            session=ChatSession(object(), object(), toctou_dir),
            artifact=str(toctou_dir),
            is_adapter=False,
            base_model="org/tiny-model",
            is_steering_only=True,
            steering_root=store.root,
        )
        with pytest.raises(ActuatorRefusal) as toctou_exc:
            loaded._steering_context(validated)
        assert toctou_exc.value.code == "steering_invalid"
        _assert_zero_torch(
            torch_preloaded,
            "import sys; from pathlib import Path; "
            "from actuator.errors import ActuatorRefusal; "
            "from actuator.server.chat import ChatSession, _LoadedModel\n"
            f"t = Path({str(toctou_dir)!r})\n"
            f"m = _LoadedModel(session=ChatSession(object(), object(), t), artifact=str(t), is_adapter=False, base_model='org/tiny-model', is_steering_only=True, steering_root=Path({str(store.root)!r}))\n"
            f"try: m._steering_context({validated!r})\n"
            "except ActuatorRefusal as exc: assert exc.code == 'steering_invalid'\n"
            "else: raise AssertionError('TOCTOU swap missed')\n"
            "assert 'torch' not in sys.modules\n",
        )
    finally:
        store.close()


def test_gguf_file_arg_and_overrides_reject_absolute_and_traversal_paths(tmp_path: Path) -> None:
    """GGUF shard filename validation refuses absolute, drive-prefixed, tilde, and traversal paths."""
    for bad in (
        "/etc/passwd.gguf",
        "\\server\\share\\model.gguf",
        "C:\\models\\model.gguf",
        "C:model.gguf",
        "~/secret.gguf",
        "../escape.gguf",
        "sub/../../escape.gguf",
        "model.bin",
    ):
        with pytest.raises(ActuatorRefusal):
            _validate_gguf_file_arg(bad)

    assert (
        _validate_gguf_file_arg("Q4_K_M/model-00001-of-00002.gguf")
        == "Q4_K_M/model-00001-of-00002.gguf"
    )

    data_file = tmp_path / "train.jsonl"
    data_file.write_text('{"text": "hello"}\n', encoding="utf-8")
    recipe_file = tmp_path / "recipe.yaml"
    recipe_file.write_text("model: org/tiny\n", encoding="utf-8")
    folder = tmp_path / "job"
    folder.mkdir()

    train_body = {
        "source_path": str(data_file),
        "model": "org/tiny-gguf",
        "overrides": {"gguf_file": "/etc/passwd.gguf"},
    }
    with pytest.raises(ActuatorRefusal):
        job_request("train", train_body, folder)
    for kind in ("recipe", "pipeline"):
        rec_body = {"source_path": str(recipe_file), "gguf_file": "/abs/path/model.gguf"}
        with pytest.raises(ActuatorRefusal):
            job_request(kind, rec_body, folder)


def test_export_base_gguf_requires_real_local_gguf_file_and_export_artifact_stays_dir_or_hub(
    tmp_path: Path,
) -> None:
    """``base_gguf`` accepts only a real local ``.gguf`` file; ``artifact`` refuses single ``.gguf`` files."""
    artifact_dir = tmp_path / "adapter"
    artifact_dir.mkdir()
    real_gguf = tmp_path / "base.gguf"
    real_gguf.write_bytes(b"GGUF")
    non_gguf = tmp_path / "secret.txt"
    non_gguf.write_text("nope", encoding="utf-8")
    spoof_link = tmp_path / "spoof.gguf"
    os.symlink(non_gguf, spoof_link)
    folder = tmp_path / "job"
    folder.mkdir()

    with pytest.raises(ActuatorRefusal):
        _validate_model_source("export", "artifact", str(real_gguf))

    def _req(base: str) -> dict[str, object]:
        return {"artifact": str(artifact_dir), "lora_gguf": True, "base_gguf": base}

    for bad in ("org/some-gguf-repo", str(artifact_dir), str(non_gguf), str(spoof_link)):
        with pytest.raises(ActuatorRefusal):
            _validate_local_gguf_file(bad)
        with pytest.raises(ActuatorRefusal):
            job_request("export", _req(bad), folder)

    assert _validate_local_gguf_file(str(real_gguf)) == str(real_gguf.resolve())
    src, _, flags = job_request("export", _req(str(real_gguf)), folder)
    assert src == str(artifact_dir.resolve()) and f"--base-gguf={real_gguf.resolve()}" in flags
