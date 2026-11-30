"""Every ``tempfile`` directory a test here creates lands in that test's ``tmp_path``.

The trainer helpers in these modules give TRL an ``output_dir`` from
``tempfile.mkdtemp``; without this they would be left in the machine's ``$TMPDIR`` on
every run. Pointing ``tempfile`` at the test's own directory (which pytest prunes)
covers every such call in one place.
"""

from __future__ import annotations

import tempfile

import pytest


@pytest.fixture(autouse=True)
def _tempfiles_in_tmp_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
