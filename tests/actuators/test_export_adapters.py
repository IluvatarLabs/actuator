"""An offline contract test for the external export seam.

It does not pretend to convert a model. Its exporter stands in for a real backend's
callable and exercises the part Actuator owns: the refusal to overwrite an existing
destination.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from actuator.actuators.export import (
    ExportRefused,
    export_backend_native,
)


def test_an_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "already-there"
    out.mkdir()
    marker = out / "owned-by-user"
    marker.write_text("keep")
    called = False

    def exporter(_source: object, _output: Path) -> None:
        nonlocal called
        called = True

    with pytest.raises(ExportRefused, match="already exists"):
        export_backend_native(object(), out, exporter=exporter)
    assert not called
    assert marker.read_text() == "keep"
