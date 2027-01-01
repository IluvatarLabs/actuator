# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Changing ``runs_folder`` never writes into a foreign folder or alters files in the old folder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from actuator.recipes.hardware import home
from actuator.server import settings
from actuator.server.api import create_app
from actuator.server.jobs import JobStore

TOKEN = "settings-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "http://127.0.0.1:8765"
VARIABLES = (
    "ACTUATOR_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


def _files(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _set_folder(store: JobStore, folder: Path) -> int:
    client = TestClient(create_app(store, token=TOKEN, port=8765), base_url=LOOPBACK)
    return client.post("/v0/settings", json={"runs_folder": str(folder)}, headers=AUTH).status_code


def test_a_new_projects_folder_leaves_the_old_one_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolate_home: None, write_job_record: Any
) -> None:
    def restart() -> JobStore:
        for name in VARIABLES:
            monkeypatch.delenv(name, raising=False)
        settings.apply(None)
        return JobStore(home())

    first = restart()
    old = first.root
    kw = {"source": "rows.jsonl", "command": ["actuator", "train"], "started_at": None}
    jid, report = write_job_record(
        old,
        "train",
        job_id="11111111-1111-4111-8111-111111111111",
        finished_at=None,
        request={},
        **kw,
    )
    report.mkdir(parents=True)
    (report / "adapter.safetensors").write_bytes(b"weights")
    first.close()

    store = JobStore(old)
    before = _files(old)
    theirs = tmp_path / "Documents"
    (theirs / "notes").mkdir(parents=True)
    (theirs / "notes" / "job.json").write_text("not ours", encoding="utf-8")
    assert _set_folder(store, theirs) == 400
    assert _files(theirs) == {"notes/job.json": hashlib.sha256(b"not ours").hexdigest()}

    drive = tmp_path / "Drive" / "Actuator"
    drive.mkdir(parents=True)
    assert _set_folder(store, drive) == 200
    store.close()

    moved = restart()
    assert moved.root == drive.resolve() and moved.jobs() == [] and _files(old) == before
    assert _set_folder(moved, old) == 200
    moved.close()

    back = restart()
    assert back.root == old and [j["id"] for j in back.jobs()] == [jid] and _files(old) == before
    back.close()

    chooser = JobStore(old)
    assert _set_folder(chooser, drive) == 200
    chooser.close()
    drive.rename(drive.with_name("unplugged"))

    fallback = restart()
    assert not drive.exists() and fallback.root == old and _files(old) == before
    fallback.close()
