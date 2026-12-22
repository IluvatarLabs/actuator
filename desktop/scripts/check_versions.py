# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Stops the desktop build before anything is built when the app's version is not one version.

The app installs ``actuator-train[app,documents]==<version>`` (which pulls
``actuator-studio==<version>``; ``desktop/src-tauri/src/install.rs``), so the app
(``tauri.conf.json``, ``Cargo.toml`` and its lock, ``package.json`` and its lock), both Python
packages (``pyproject.toml``, ``studio/pyproject.toml``, and their cross-package ``==`` pins)
and the tag the installers are attached to must all name the same version. A pushed tag that is
not ``v<version>`` (a release of the Python packages alone, say) builds and attaches nothing.

The app, ``scripts/install.sh``, and ``deploy/Dockerfile`` each pin a uv release (and the app
and ``install.sh`` check each archive's SHA-256), so all three must pin the same ``UV_VERSION``,
and for every archive ``install.sh`` names, ``install.rs`` must carry the same hash.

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
    desktop_package_lock = json.loads(
        (root / "desktop" / "package-lock.json").read_text(encoding="utf-8")
    )
    root_pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    studio_pyproject = tomllib.loads(
        (root / "studio" / "pyproject.toml").read_text(encoding="utf-8")
    )
    app_extra = root_pyproject["project"]["optional-dependencies"]["app"]
    studio_deps = studio_pyproject["project"]["dependencies"]
    found = {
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
        "desktop/package-lock.json": desktop_package_lock["version"],
    }
    lock_packages = desktop_package_lock.get("packages")
    if isinstance(lock_packages, dict) and "" in lock_packages:
        lock_root = lock_packages[""]
        if (
            not isinstance(lock_root, dict)
            or not isinstance(lock_root.get("version"), str)
            or not lock_root["version"].strip()
        ):
            raise ValueError('desktop/package-lock.json packages[""] must declare version')
        found['desktop/package-lock.json packages[""]'] = lock_root["version"]
    found.update(
        {
            "pyproject.toml": root_pyproject["project"]["version"],
            "pyproject.toml [app] actuator-studio pin": _exact_pin(
                app_extra, "actuator-studio", "pyproject.toml [app]"
            ),
            "studio/pyproject.toml": studio_pyproject["project"]["version"],
            "studio/pyproject.toml actuator-train pin": _exact_pin(
                studio_deps, "actuator-train", "studio/pyproject.toml"
            ),
        }
    )
    return found


_RS_UV_VERSION = re.compile(r'^const UV_VERSION: &str = "([^"]+)";$', re.MULTILINE)
_RS_UV_ASSET = re.compile(r'\("(uv-[^"]+)",\s*"([^"]+)"\)')
_SH_UV_VERSION = re.compile(r"^UV_VERSION=(\S+)$", re.MULTILINE)
_SH_UV_ASSET = re.compile(r"UV_ASSET=(\S+)\s+UV_SHA256=(\S+)")
_DOCKER_UV_VERSION = re.compile(r"ghcr\.io/astral-sh/uv:([^\s/]+)")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def uv_pin_errors(root: Path) -> list[str]:
    """Where ``scripts/install.sh`` or ``deploy/Dockerfile``'s pinned uv differs from ``install.rs``."""
    rs_path, sh_path, docker_path = (
        "desktop/src-tauri/src/install.rs",
        "scripts/install.sh",
        "deploy/Dockerfile",
    )
    rs = (root / rs_path).read_text(encoding="utf-8")
    sh = (root / sh_path).read_text(encoding="utf-8")
    docker = (root / docker_path).read_text(encoding="utf-8")
    rs_versions, sh_versions = _RS_UV_VERSION.findall(rs), _SH_UV_VERSION.findall(sh)
    docker_versions = _DOCKER_UV_VERSION.findall(docker)
    rs_pairs, sh_assets = _RS_UV_ASSET.findall(rs), _SH_UV_ASSET.findall(sh)
    rs_assets = dict(rs_pairs)
    errors = []
    if len(rs_versions) != 1 or len(sh_versions) != 1:
        errors.append(
            f"one UV_VERSION could not be read from each of {rs_path} "
            f"({rs_versions or 'none'}) and {sh_path} ({sh_versions or 'none'})"
        )
    elif rs_versions != sh_versions:
        errors.append(f"{rs_path} pins uv {rs_versions[0]} and {sh_path} pins uv {sh_versions[0]}")
    if len(docker_versions) != 1:
        errors.append(
            f"one ghcr.io/astral-sh/uv:<version> pin could not be read from {docker_path} "
            f"({docker_versions or 'none'})"
        )
    elif len(rs_versions) == 1 and docker_versions[0] != rs_versions[0]:
        errors.append(
            f"{docker_path} pins uv {docker_versions[0]} and {rs_path} pins uv {rs_versions[0]}"
        )
    if not rs_assets or not sh_assets:
        errors.append(f"no uv archive and SHA-256 could be read from {rs_path} or {sh_path}")
    sh_asset_defs = len(re.findall(r"\bUV_ASSET=", sh))
    sh_sha_defs = len(re.findall(r"\bUV_SHA256=", sh))
    if len(sh_assets) != sh_asset_defs or len(sh_assets) != sh_sha_defs:
        errors.append(
            f"{sh_path} has unmatched UV_ASSET/UV_SHA256 assignments "
            f"({len(sh_assets)} paired, {sh_asset_defs} UV_ASSET, {sh_sha_defs} UV_SHA256)"
        )
    for asset, digest in rs_pairs:
        if not _SHA256_RE.match(digest):
            errors.append(f"{rs_path} pins {asset} with a malformed SHA-256 ({digest!r})")
    for asset, digest in sh_assets:
        if not _SHA256_RE.match(digest):
            errors.append(f"{sh_path} pins {asset} with a malformed SHA-256 ({digest!r})")
        elif asset not in rs_assets:
            errors.append(f"{sh_path} pins {asset}, which {rs_path} does not")
        elif rs_assets[asset] != digest:
            errors.append(
                f"{asset}: {sh_path} expects SHA-256 {digest}, {rs_path} {rs_assets[asset]}"
            )
    return errors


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
    try:
        uv_errors = uv_pin_errors(args.root)
    except (OSError, ValueError) as exc:
        uv_errors = [f"the pinned uv could not be read: {exc!r}"]
    if uv_errors:
        print(
            "error: the app, scripts/install.sh, and deploy/Dockerfile must pin the same uv release and hashes:",
            file=sys.stderr,
        )
        for line in uv_errors:
            print(f"  {line}", file=sys.stderr)
    if len(set(found.values())) != 1:
        print(
            "error: these files name different versions; give them all the same one:",
            file=sys.stderr,
        )
        for path, version in found.items():
            print(f"  {path}: {version}", file=sys.stderr)
        return 1
    if uv_errors:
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
