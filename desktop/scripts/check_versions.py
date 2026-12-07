# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Stops the desktop build before anything is built when the app's version is not one version.

The app installs its Python side from the tag ``v<app version>`` (``desktop/src-tauri/src/install.rs``),
so the app (``tauri.conf.json``, ``Cargo.toml`` and its lock, ``package.json``), the Python package
(``pyproject.toml``) and the tag the installers are attached to must all name the same version.
A pushed tag that is not ``v<version>`` (a release of the Python package alone, say) builds and
attaches nothing.

    python3 desktop/scripts/check_versions.py [--tag TAG] [--root DIR]

Prints ``v<version>``, the tag to attach to, and exits 0; exits 1 saying what disagrees otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path


def versions(root: Path) -> dict[str, str]:
    """Each file that names the app's version, with the version it names."""
    shell = root / "desktop" / "src-tauri"
    lock = tomllib.loads((shell / "Cargo.lock").read_text(encoding="utf-8"))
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
        "pyproject.toml": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["version"],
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
            f"side from {tag}, so no installer is built or attached for {args.tag}.",
            file=sys.stderr,
        )
        return 1
    print(tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
