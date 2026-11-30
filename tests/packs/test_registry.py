"""The pack registry: one manifest validator, one discovery path, no privileged tier.

The property that matters: first-party and third-party packs must be
indistinguishable to the runtime.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from actuator.packs.manifest import (
    parse_manifest,
)
from actuator.packs.scaffold import KINDS, scaffold

# ---------------------------------------------------------------------------
# scaffolding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_scaffold_produces_something_the_registry_accepts(kind: str, tmp_path: Path) -> None:
    """A scaffold whose output the registry then refuses is worse than a blank
    directory: the first thing an author does is install it."""
    import sys

    report = scaffold(kind, "demo-thing", dest=tmp_path)
    root = Path(report.root)
    assert (root / "pyproject.toml").exists()
    assert "actuator.packs" in (root / "pyproject.toml").read_text()

    sys.path.insert(0, str(root))
    try:
        module = __import__("actuator_pack_demo_thing")
        manifest = parse_manifest(module.MANIFEST, source="demo:demo-thing")
        from actuator.packs.discovery import _verify, _verify_runtime

        assert _verify(manifest, Path(module.__file__).parent) == ()
        assert _verify_runtime(manifest) == ()
    finally:
        sys.path.remove(str(root))
        sys.modules.pop("actuator_pack_demo_thing", None)
    assert manifest.name == "demo-thing"
