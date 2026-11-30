"""The distribution must build, and a probe pack must survive the build.

*Everything extendable is a pip-installable pack*: that is the registry's whole
shape, so a tree whose wheel cannot be produced has not shipped the shape. A file
added to the wheel twice makes ``pip install .`` fail outright:

    ValueError: A second file is being added to the wheel archive at the same
    path: `actuator/probes/packs/format-invariants/PROVENANCE.md`.
    The most likely cause of this is an entry in the
    `tool.hatch.build.targets.wheel.force-include` table.

An editable install writes a ``.pth`` and never exercises the wheel builder.
This test runs the builder and inspects the packaged bytes; it requires the
declared development dependency ``hatchling``.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

PACK_DATA_SUFFIXES = (".json", ".jsonl", ".md")
"""A pack is a ``pack.json``, one or more prompt ``.jsonl`` files and a
``PROVENANCE.md``, none of them code. If the wheel carries the ``.py`` files and not
these, a pack resolves to an empty directory at runtime and every probe score is a
score of nothing."""


def test_a_wheel_builds_and_carries_every_probe_pack_file(tmp_path) -> None:
    """The check that actually settles it: run the builder.

    Skipped only where the declared build backend is absent; a skip provides
    no wheel-build proof.
    """
    hatchling = pytest.importorskip(
        "hatchling", reason="the declared build backend is not installed in this venv"
    )
    assert hatchling
    from hatchling.builders.wheel import WheelBuilder

    builder = WheelBuilder(str(REPO))
    built = list(builder.build(directory=str(tmp_path), versions=["standard"]))
    assert len(built) == 1, built
    with zipfile.ZipFile(built[0]) as archive:
        names = set(archive.namelist())

    expected = {
        str(p.relative_to(REPO))
        for p in (REPO / "actuator" / "probes" / "packs").rglob("*")
        if p.suffix in PACK_DATA_SUFFIXES
    }
    assert expected, "no probe-pack data files found at all"
    missing = sorted(expected - names)
    assert not missing, (
        f"the wheel builds but ships no pack data: {missing}. A pack that resolves "
        f"to an empty directory at runtime scores nothing and says nothing."
    )
    assert "actuator/probes/pack.py" in names

    # Same failure class, different data: the workflow templates are package
    # data too, and `actuator workflow-template` resolves them from the installed
    # package. A wheel without them makes the command list names it cannot emit.
    templates = {
        str(p.relative_to(REPO))
        for p in (REPO / "actuator" / "recipes" / "templates").glob("*.yaml")
    }
    assert templates, "no workflow templates found at all"
    missing_templates = sorted(templates - names)
    assert not missing_templates, (
        f"the wheel builds but ships no workflow templates: {missing_templates}"
    )

    # Same failure class again, for the server, search, web app and example data: a wheel
    # that ships `actuator serve` without the static files it serves, a `search`
    # command without its package, or a wheel-only first run with no example data.
    # `.DS_Store` is the one name here that .gitignore excludes from the wheel;
    # every other file must ship.
    for package in ("server", "search", "ui/static", "examples"):
        files = {
            str(p.relative_to(REPO))
            for p in (REPO / "actuator" / package).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        }
        assert files, f"no files under actuator/{package} at all"
        missing_files = sorted(files - names)
        assert not missing_files, f"the wheel builds without actuator/{package}: {missing_files}"
