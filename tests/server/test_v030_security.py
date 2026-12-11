# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What a real run cannot safely show of chat steering: that a steering artifact is confined to
the server's runs directory, including through symlinks and a swap made after validation.

Each test here guards code or files escaping that confinement, which a real chat cannot show
safely (it would have to load the escaped file). Everything else about these routes is shown by
running them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.adapters import loading as adapter_loading
from actuator.adapters.inference import chat as inference_chat
from actuator.errors import ActuatorRefusal
from actuator.server import settings as server_settings
from actuator.server.api import create_app
from actuator.server.chat import ChatSessionManager, _LoadedModel, validate_chat_steering
from actuator.server.jobs import JobStore
from actuator.surgery.steer import STEERING_SCHEMA

TOKEN = "security-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"


def _isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    monkeypatch.setattr(server_settings, "_started", None)
    server_settings.apply(None)


def _write_steering_dir(folder: Path, *, schema: str = STEERING_SCHEMA) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "steering.safetensors").write_bytes(b"fake-safetensors")
    (folder / "steering.json").write_text(
        json.dumps(
            {
                "schema": schema,
                "model": "org/tiny-model",
                "preset": "concise",
                "default_strength": 1.0,
                "layers": [0],
            }
        ),
        encoding="utf-8",
    )
    return folder


def _write_fake_model_dir(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps({"model_type": "llama", "max_position_embeddings": 2048}),
        encoding="utf-8",
    )
    return folder


def test_chat_steering_stays_inside_the_runs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steering artifact outside the server's runs folder is refused on both chat streams:
    given by its path, through a folder that is a link to one, and through a folder inside the
    runs folder whose weights file is a link to one."""
    _isolate_settings(tmp_path, monkeypatch)
    store = JobStore(tmp_path / "jobs")
    try:
        model_dir = _write_fake_model_dir(store.root / "model-run" / "model")
        outside_steer = _write_steering_dir(tmp_path / "outside-steer")

        # Symlink inside store.root escaping to outside directory.
        escaping_dir_link = store.root / "symlink-escape-dir"
        os.symlink(outside_steer, escaping_dir_link)

        # Directory inside store.root whose weights file is a symlink escaping outside store.root.
        sneaky_dir = store.root / "sneaky-file-link"
        sneaky_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(outside_steer / "steering.safetensors", sneaky_dir / "steering.safetensors")
        (sneaky_dir / "steering.json").write_text(
            (outside_steer / "steering.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        class _NeverLoaded:
            def __init__(self, artifact_path: str, base_model: str | None = None) -> None:
                self.artifact = str(artifact_path)

            def stream_tokens(self, *args: Any, **kwargs: Any):
                raise AssertionError("a refused request reached the model")
                yield ""

            def close(self) -> None:
                return None

        # Avoid importing transformers/torch when inspecting the minimal fake model directory.
        monkeypatch.setattr(inference_chat, "thinking_of", lambda _target: (False, None))
        monkeypatch.setattr(adapter_loading, "holds_processor", lambda _target: False)

        manager = ChatSessionManager(
            store.admission_lock,
            store.has_active_jobs,
            loader=lambda path, base_model=None: _NeverLoaded(path, base_model=base_model),
            allowed_steering_root=store.root,
        )
        monkeypatch.setattr(manager, "refuse_without_engine", lambda: None)
        client = TestClient(
            create_app(store, token=TOKEN, port=8765, chat_manager=manager),
            base_url=LOOPBACK,
        )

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
                assert resp.status_code == 400, f"{endpoint} accepted {escaping}: {resp.text}"
                assert resp.json()["error"]["code"] == "steering_invalid"
        assert "torch" not in sys.modules
    finally:
        store.close()


def test_chat_steering_swap_after_validation_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A steering file swapped for a link outside the runs folder after the request validated it is
    caught before it is opened (zero PyTorch needed)."""
    _isolate_settings(tmp_path, monkeypatch)
    store = JobStore(tmp_path / "jobs")
    try:
        outside_steer = _write_steering_dir(tmp_path / "toctou-outside")
        toctou_dir = _write_steering_dir(store.root / "toctou-steer")
        validated = validate_chat_steering(
            {"artifact": str(toctou_dir), "strength": 1.0},
            allowed_root=store.root,
        )
        assert validated is not None
        (toctou_dir / "steering.safetensors").unlink()
        os.symlink(outside_steer / "steering.safetensors", toctou_dir / "steering.safetensors")

        loaded = _LoadedModel(
            key=str(toctou_dir),
            artifact=str(toctou_dir),
            is_adapter=False,
            base_model="org/tiny-model",
            model=object(),
            tokenizer=object(),
            is_steering_only=True,
            steering_root=store.root,
        )
        with pytest.raises(ActuatorRefusal) as toctou_exc:
            loaded._steering_context(validated)
        assert toctou_exc.value.code == "steering_invalid"
        assert "torch" not in sys.modules
    finally:
        store.close()
