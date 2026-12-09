# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Stops the desktop build before anything is built when the app's version is not one version.

The app installs ``actuator-train[app,documents]==<version>`` (which pulls
``actuator-studio==<version>``; ``desktop/src-tauri/src/install.rs``), so the app
(``tauri.conf.json``, ``Cargo.toml`` and its lock, ``package.json``), both Python packages
(``pyproject.toml``, ``studio/pyproject.toml``, and their cross-package ``==`` pins) and the
tag the installers are attached to must all name the same version. A pushed tag that is not
``v<version>`` (a release of the Python packages alone, say) builds and attaches nothing.

    python3 desktop/scripts/check_versions.py [--tag TAG] [--root DIR]

Prints ``v<version>``, the tag to attach to, and exits 0; exits 1 saying what disagrees otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path


def _exact_pin(requirements: list[str], package: str, source: str) -> str:
    """Return the pinned version from an exact ``package==<ver>`` requirement."""
    pattern = re.compile(rf"^{re.escape(package)}\s*==\s*([^\s;]+)\s*(?:;.*)?$")
    for item in requirements:
        match = pattern.match(item.strip())
        if match:
            return match.group(1)
    raise ValueError(f"{source} must pin {package}==<version>")


def versions(root: Path) -> dict[str, str]:
    """Each file and cross-package pin that names the app's version, with the version it names."""
    shell = root / "desktop" / "src-tauri"
    lock = tomllib.loads((shell / "Cargo.lock").read_text(encoding="utf-8"))
    root_pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    studio_pyproject = tomllib.loads(
        (root / "studio" / "pyproject.toml").read_text(encoding="utf-8")
    )
    app_extra = root_pyproject["project"]["optional-dependencies"]["app"]
    studio_deps = studio_pyproject["project"]["dependencies"]
    return {
        "desktop/src-tauri/tauri.conf.json": json.loads(
            (shell / "tauri.conf.json").read_text(encoding="utf-8")
        )["version"],
        "desktop/src-tauri/Cargo.toml": tomllib.loads(
            (shell / "Cargo.toml").read_text(encoding="utf-8")
        )["package"]["version"],
        "desktop/src-tauri/Cargo.lock": next(
            p["version"] for p in lock["package"] if p["name"] == "actuator-desktop"
        ),
        "desktop/package.json": json.loads(
            (root / "desktop" / "package.json").read_text(encoding="utf-8")
        )["version"],
        "pyproject.toml": root_pyproject["project"]["version"],
        "pyproject.toml [app] actuator-studio pin": _exact_pin(
            app_extra, "actuator-studio", "pyproject.toml [app]"
        ),
        "studio/pyproject.toml": studio_pyproject["project"]["version"],
        "studio/pyproject.toml actuator-train pin": _exact_pin(
            studio_deps, "actuator-train", "studio/pyproject.toml"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tag", default="", help="the tag that was pushed (none: a build without one)"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2], help="the checkout"
    )
    args = parser.parse_args(argv)
    try:
        found = versions(args.root)
    except (OSError, KeyError, StopIteration, ValueError) as exc:
        print(f"error: the app's version could not be read: {exc!r}", file=sys.stderr)
        return 1
    if len(set(found.values())) != 1:
        print(
            "error: these files name different versions; give them all the same one:",
            file=sys.stderr,
        )
        for path, version in found.items():
            print(f"  {path}: {version}", file=sys.stderr)
        return 1
    tag = f"v{next(iter(found.values()))}"
    if args.tag and args.tag != tag:
        print(
            f"error: the tag {args.tag} is not {tag}, the app's version. The app installs its Python "
            f"side at {tag}, so no installer is built or attached for {args.tag}.",
            file=sys.stderr,
        )
        return 1
    print(tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
