# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Hatchling build hook for the ``actuator-studio`` AGPL-3.0-only distribution.

Maps ``actuator/server/`` and ``actuator/ui/static/`` from the repository root (when
building from a checkout) or from ``_src/actuator/`` (when rebuilding a wheel from an
unpacked sdist) into the distribution without duplicating source files in git or relying
on OS symlinks. Never includes ``actuator/__init__.py``, ``actuator/ui/__init__.py``, or
``actuator/ui/models.json``, which belong to the Apache-2.0 ``actuator-train`` package.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_SKIP_FILES = frozenset({".DS_Store"})
_SKIP_SUFFIXES = (".pyc", ".pyo")
_LICENSE_FILES = ("COPYING", "NOTICE", "THIRD-PARTY-NOTICES.md")
_FORBIDDEN_TARGETS = frozenset(
    {
        "actuator/__init__.py",
        "actuator/ui/__init__.py",
        "actuator/ui/models.json",
    }
)


def _iter_clean_files(base: Path) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if path.name in _SKIP_FILES or path.suffix in _SKIP_SUFFIXES:
            continue
        files.append((path, rel.as_posix()))
    return files


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        root = Path(self.root).resolve()
        staged_server = root / "_src" / "actuator" / "server"
        staged_static = root / "_src" / "actuator" / "ui" / "static"

        if staged_server.is_dir() and staged_static.is_dir():
            server_dir, static_dir = staged_server, staged_static
            from_checkout = False
        else:
            repo = root.parent
            server_dir = repo / "actuator" / "server"
            static_dir = repo / "actuator" / "ui" / "static"
            if not server_dir.is_dir() or not static_dir.is_dir():
                raise FileNotFoundError(
                    f"Cannot locate Actuator Studio sources in {root / '_src'} "
                    f"or {repo / 'actuator'}"
                )
            from_checkout = True
            for filename in _LICENSE_FILES:
                repo_copy = repo / filename
                studio_copy = root / filename
                if not studio_copy.is_file():
                    raise FileNotFoundError(f"Missing studio/{filename}")
                if repo_copy.is_file() and repo_copy.read_bytes() != studio_copy.read_bytes():
                    raise RuntimeError(
                        f"studio/{filename} differs from {filename}; "
                        f"synchronize them before building"
                    )

        if not (server_dir / "api.py").is_file():
            raise FileNotFoundError(f"Missing server entrypoint: {server_dir / 'api.py'}")
        if not (static_dir / "index.html").is_file():
            raise FileNotFoundError(
                f"Missing built Studio UI bundle: {static_dir / 'index.html'}"
            )

        if self.target_name == "wheel" and version == "editable" and from_checkout:
            # In a workspace editable install, `actuator-train` exposes the repository root on
            # sys.path (already containing actuator/server and actuator/ui/static directly).
            # Keeping force_include empty avoids shadowing live checkout files in site-packages.
            return

        prefix = "_src/" if self.target_name == "sdist" else ""
        force_include = build_data.setdefault("force_include", {})
        for source_dir, rel_root in (
            (server_dir, "actuator/server"),
            (static_dir, "actuator/ui/static"),
        ):
            for file_path, rel_posix in _iter_clean_files(source_dir):
                logical_target = f"{rel_root}/{rel_posix}"
                if logical_target in _FORBIDDEN_TARGETS:
                    raise RuntimeError(f"actuator-studio must not package {logical_target}")
                force_include[str(file_path)] = f"{prefix}{logical_target}"
