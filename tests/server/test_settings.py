# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Changing where projects are kept moves, deletes and hides nothing a person has without saying so."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from actuator.recipes.hardware import home
from actuator.server import settings
from actuator.server.api import create_app
from actuator.server.jobs import JobStore

TOKEN = "settings-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
VARIABLES = ("ACTUATOR_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "HF_HUB_OFFLINE",
             "TRANSFORMERS_OFFLINE")


def _files(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_a_new_projects_folder_leaves_the_old_one_whole_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    monkeypatch.setattr(settings, "_started", None)

    def restart() -> JobStore:
        """What a new server process does: a fresh environment, the saved settings, the store."""
        for name in VARIABLES:
            monkeypatch.delenv(name, raising=False)
        settings.apply(None)
        return JobStore(home())

    first = restart()
    old = first.root
    job = old / "11111111-1111-4111-8111-111111111111"
    (job / "report").mkdir(parents=True)
    (job / "report" / "adapter.safetensors").write_bytes(b"weights")
    (job / "job.json").write_text(json.dumps({
        "id": job.name, "kind": "train", "status": "finished", "exit_code": 0, "cancelled": False,
        "report": str(job / "report"), "source": "rows.jsonl", "command": ["actuator", "train"],
        "created_at": "2026-12-04T10:00:00+00:00", "started_at": None, "finished_at": None,
        "request": {}, "project": "Poems",
    }), encoding="utf-8")
    first.close()
    store = JobStore(old)
    before = _files(old)
    client = TestClient(create_app(store, token=TOKEN, allow_test_hosts=True))

    # A folder holding someone else's files is refused, and nothing is written in it.
    theirs = tmp_path / "Documents"
    (theirs / "notes").mkdir(parents=True)
    (theirs / "notes" / "job.json").write_text("not ours", encoding="utf-8")
    assert client.post("/v0/settings", json={"runs_folder": str(theirs)}, headers=AUTH).status_code == 400
    assert _files(theirs) == {"notes/job.json": hashlib.sha256(b"not ours").hexdigest()}

    # An empty folder is taken; until the server starts again nothing changes, and it says so.
    drive = tmp_path / "Drive" / "Actuator"
    drive.mkdir(parents=True)
    saved = client.post("/v0/settings", json={"runs_folder": str(drive)}, headers=AUTH).json()
    assert saved["runs_folder"]["pending"] is True and saved["runs_folder"]["value"] == str(old)
    assert [j["id"] for j in client.get("/v0/jobs", headers=AUTH).json()["jobs"]] == [job.name]
    store.close()

    # After the restart the new folder is used, and the old one is exactly as it was.
    moved = restart()
    assert moved.root == drive.resolve() and moved.jobs() == []
    assert _files(old) == before
    on_drive = TestClient(create_app(moved, token=TOKEN, allow_test_hosts=True))

    # Choosing the old folder again lists its project again, every file of it as it was.
    assert on_drive.post("/v0/settings", json={"runs_folder": str(old)}, headers=AUTH).status_code == 200
    moved.close()
    back = restart()
    assert back.root == old and [j["id"] for j in back.jobs()] == [job.name]
    assert _files(old) == before
    back.close()

    # A chosen folder that is not there when the server starts (its drive not connected) is not
    # used and never made; it is reported missing, so the screen says where runs go instead.
    chooser = JobStore(old)
    picked = TestClient(create_app(chooser, token=TOKEN, allow_test_hosts=True))
    assert picked.post("/v0/settings", json={"runs_folder": str(drive)}, headers=AUTH).status_code == 200
    chooser.close()
    drive.rename(drive.with_name("unplugged"))
    fallback = restart()
    assert not drive.exists() and fallback.root == old
    shown = settings.state(fallback.root)["runs_folder"]
    assert shown["missing"] is True and shown["saved"] == str(drive.resolve(strict=False))
    assert [j["id"] for j in fallback.jobs()] == [job.name]
    fallback.close()
