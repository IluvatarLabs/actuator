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
import subprocess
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


def _assert_zero_torch_or_subprocess(
    *, preloaded: bool, snippet: str, env_extra: dict[str, str] | None = None
) -> None:
    """Assert ``torch`` was not imported by the steering security check.

    When run standalone, ``"torch" not in sys.modules`` is asserted directly in-process.
    When an earlier pytest module in the same session already imported ``torch`` (e.g.
    ``tests/adapters/test_gguf_kernels.py``), verify the exact same zero-PyTorch invariant
    inside a fresh isolated Python subprocess so the check is never weakened.
    """
    if not preloaded:
        assert "torch" not in sys.modules
        return
    env = {**os.environ, **(env_extra or {})}
    repo_root = str(Path(__file__).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"zero-torch subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_chat_steering_stays_inside_the_runs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steering artifact outside the server's runs folder is refused on both chat streams:
    given by its path, through a folder that is a link to one, and through a folder inside the
    runs folder whose weights file is a link to one."""
    torch_preloaded = "torch" in sys.modules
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
        _assert_zero_torch_or_subprocess(
            preloaded=torch_preloaded,
            snippet=(
                "import sys\n"
                "from pathlib import Path\n"
                "from actuator.errors import ActuatorRefusal\n"
                "from actuator.server.chat import validate_chat_steering\n"
                f"root = Path({str(store.root)!r})\n"
                f"for target in ({str(outside_steer)!r}, {str(escaping_dir_link)!r}, {str(sneaky_dir)!r}):\n"
                "    try:\n"
                "        validate_chat_steering({'artifact': target, 'strength': 1.0}, allowed_root=root)\n"
                "    except ActuatorRefusal as exc:\n"
                "        assert exc.code == 'steering_invalid', exc.code\n"
                "    else:\n"
                "        raise AssertionError(f'accepted {target}')\n"
                "assert 'torch' not in sys.modules, 'torch was imported during steering validation'\n"
            ),
        )
    finally:
        store.close()


def test_chat_steering_swap_after_validation_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A steering file swapped for a link outside the runs folder after the request validated it is
    caught before it is opened (zero PyTorch needed)."""
    torch_preloaded = "torch" in sys.modules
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
        _assert_zero_torch_or_subprocess(
            preloaded=torch_preloaded,
            snippet=(
                "import sys\n"
                "from pathlib import Path\n"
                "from actuator.errors import ActuatorRefusal\n"
                "from actuator.server.chat import _LoadedModel\n"
                f"root = Path({str(store.root)!r})\n"
                f"toctou = Path({str(toctou_dir)!r})\n"
                "loaded = _LoadedModel(key=str(toctou), artifact=str(toctou), is_adapter=False, "
                "base_model='org/tiny-model', model=object(), tokenizer=object(), "
                "is_steering_only=True, steering_root=root)\n"
                "try:\n"
                f"    loaded._steering_context({validated!r})\n"
                "except ActuatorRefusal as exc:\n"
                "    assert exc.code == 'steering_invalid', exc.code\n"
                "else:\n"
                "    raise AssertionError('TOCTOU symlink swap was not caught')\n"
                "assert 'torch' not in sys.modules, 'torch was imported during TOCTOU steering check'\n"
            ),
        )
    finally:
        store.close()


def test_gguf_file_arg_and_overrides_reject_absolute_and_traversal_paths(tmp_path: Path) -> None:
    """GGUF shard filename validation refuses absolute, drive-prefixed, tilde, and traversal paths
    across top-level ``gguf_file``, ``overrides.gguf_file``, and ``recipe``/``pipeline`` requests."""
    from actuator.server.jobs import _validate_gguf_file_arg, job_request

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

    # train overrides.gguf_file must be validated
    with pytest.raises(ActuatorRefusal):
        job_request(
            "train",
            {
                "source_path": str(data_file),
                "model": "org/tiny-gguf",
                "overrides": {"gguf_file": "/etc/passwd.gguf"},
            },
            folder,
        )

    # recipe and pipeline body.gguf_file must be validated
    for kind in ("recipe", "pipeline"):
        with pytest.raises(ActuatorRefusal):
            job_request(
                kind,
                {
                    "source_path": str(recipe_file),
                    "gguf_file": "/abs/path/model.gguf",
                },
                folder,
            )


def test_export_base_gguf_requires_real_local_gguf_file_and_export_artifact_stays_dir_or_hub(
    tmp_path: Path,
) -> None:
    """``export`` accepts only a real local ``.gguf`` file (never Hub IDs, directories, or
    symlinks to non-``.gguf`` files) for ``base_gguf``, and refuses single ``.gguf`` files as
    ``artifact``."""
    from actuator.server.jobs import _validate_local_gguf_file, _validate_model_source, job_request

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

    # export artifact must reject single .gguf files (dir_or_hub_kinds only)
    with pytest.raises(ActuatorRefusal):
        _validate_model_source("export", "artifact", str(real_gguf))

    # base_gguf rejects Hub IDs, directories, non-gguf files, and spoofed symlinks
    for bad in ("org/some-gguf-repo", str(artifact_dir), str(non_gguf), str(spoof_link)):
        with pytest.raises(ActuatorRefusal):
            _validate_local_gguf_file(bad)
        with pytest.raises(ActuatorRefusal):
            job_request(
                "export",
                {"artifact": str(artifact_dir), "lora_gguf": True, "base_gguf": bad},
                folder,
            )

    # Valid local .gguf file is accepted and resolved
    assert _validate_local_gguf_file(str(real_gguf)) == str(real_gguf.resolve())
    src, _, flags = job_request(
        "export",
        {"artifact": str(artifact_dir), "lora_gguf": True, "base_gguf": str(real_gguf)},
        folder,
    )
    assert src == str(artifact_dir.resolve())
    assert f"--base-gguf={real_gguf.resolve()}" in flags


def test_export_options_lora_gguf_uses_adapter_path_on_merged_lora_run(tmp_path: Path) -> None:
    """On a merged LoRA run where ``kept`` points to ``export-native`` and the PEFT adapter lives
    in sibling ``adapter/``, the ``lora-gguf`` export option must target ``adapter/`` rather than
    the merged checkpoint directory."""
    from actuator.server.exports import export_options

    run_dir = tmp_path / "run-merged-lora"
    merged_dir = run_dir / "export-native"
    adapter_dir = run_dir / "adapter"
    merged_dir.mkdir(parents=True)
    adapter_dir.mkdir(parents=True)
    (merged_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 64}), encoding="utf-8"
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "base_model_name_or_path": "org/tiny"}),
        encoding="utf-8",
    )

    result = export_options(
        {"id": "job-1", "kind": "train", "ended": "completed", "project": "demo"},
        kept=(merged_dir, False),
        verified={"ok": True},
    )
    all_entries = result["main"] + result["more"]
    lora_entries = [item for item in all_entries if item["id"] == "lora-gguf"]
    assert len(lora_entries) == 1
    assert lora_entries[0]["request"]["artifact"] == str(adapter_dir)
    assert str(adapter_dir) in lora_entries[0]["command"]
    assert str(merged_dir) not in lora_entries[0]["command"]
