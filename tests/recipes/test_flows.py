"""A run never writes over an earlier run's record in its folder unless asked, and replacing one
deletes only that run's own files from the folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from actuator.recipes.pipeline import FlowError, claim_run_dir


def test_claim_run_dir_refuses_existing_record_unless_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    claim_run_dir(run_dir)
    (run_dir / "receipt.json").write_text("{}", encoding="utf-8")
    (run_dir / "notes.txt").write_text("mine", encoding="utf-8")

    with pytest.raises(FlowError):
        claim_run_dir(run_dir, overwrite=False)
    assert (run_dir / "receipt.json").read_text(encoding="utf-8") == "{}"

    assert claim_run_dir(run_dir, overwrite=True) == run_dir
    assert not (run_dir / "receipt.json").exists()
    assert (run_dir / "notes.txt").read_text(encoding="utf-8") == "mine"
