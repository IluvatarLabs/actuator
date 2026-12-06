"""Wheel build and packaging verification.

Builds a real wheel via Hatchling and asserts that all required runtime data
ships inside the archive (UI static bundle, production YAML catalog, examples,
named presets, probe packs, control, CLI, and server), that frontend build
sources under ``actuator/ui/web/`` stay out of the runtime wheel, and that
``pyproject.toml`` declares clean native extras and CLI entry points.
"""

from __future__ import annotations

import shutil
import tomllib
import zipfile
from pathlib import Path

import pytest

from actuator.recipes import catalog as recipe_catalog

REPO = Path(__file__).resolve().parents[1]

PACK_DATA_SUFFIXES = (".json", ".jsonl", ".md")


def test_pyproject_declares_clean_v2_extras_and_no_stale_entry_points() -> None:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    extras = project["optional-dependencies"]

    assert project["name"] == "actuator-train"
    assert project["version"] == "0.2.3"

    for name in ("app", "unsloth", "documents", "merge", "heretic", "vllm-export", "rl", "cuda", "mlx", "track", "dev"):
        assert name in extras, f"missing expected optional extra [{name}] in pyproject.toml"

    assert any(dep.startswith("fastapi") for dep in extras["app"])
    assert any(dep.startswith("uvicorn") for dep in extras["app"])
    assert any(dep.startswith("python-multipart") for dep in extras["app"])
    assert any(dep.startswith("httpx") for dep in extras["dev"])
    assert any(dep == "actuator-train[trl]" for dep in extras["cuda"]), extras["cuda"]
    assert any(dep == "actuator-train[trl]" for dep in extras["mlx"]), extras["mlx"]
    assert any(dep.startswith("huggingface-hub") for dep in extras["mlx"]), extras["mlx"]
    assert all("2026.10.8" not in dep for dep in extras["unsloth"]), extras["unsloth"]
    assert any("unsloth>=2026.11" in dep for dep in extras["unsloth"]), extras["unsloth"]

    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    locked_pkg = next(p for p in lock["package"] if p["name"] == "actuator-train")
    locked_cuda = {d["name"] for d in locked_pkg["optional-dependencies"]["cuda"]}
    locked_mlx = {d["name"] for d in locked_pkg["optional-dependencies"]["mlx"]}
    for must in ("torch", "transformers", "trl", "peft", "datasets", "accelerate"):
        assert must in locked_cuda, f"{must} missing from uv.lock [cuda]: {sorted(locked_cuda)}"
        assert must in locked_mlx, f"{must} missing from uv.lock [mlx]: {sorted(locked_mlx)}"

    entry_points = project.get("entry-points") or {}
    assert not entry_points, f"unexpected entry-points in pyproject.toml: {entry_points}"
    assert project["scripts"]["actuator"] == "actuator.cli:main"


def test_a_wheel_builds_and_carries_all_package_data(tmp_path: Path) -> None:
    """Build a standard wheel and verify all runtime assets ship inside it."""
    pytest.importorskip(
        "hatchling", reason="the declared build backend is not installed in this venv"
    )
    from hatchling.builders.wheel import WheelBuilder

    builder = WheelBuilder(str(REPO))
    built = list(builder.build(directory=str(tmp_path), versions=["standard"]))
    assert len(built) == 1, built
    assert Path(built[0]).name.startswith("actuator_train-0.2.3-"), built[0]
    with zipfile.ZipFile(built[0]) as archive:
        names = set(archive.namelist())
        meta_name = next(n for n in names if n.endswith("/METADATA"))
        metadata = archive.read(meta_name).decode("utf-8")

    # Self-referencing extras ([cuda], [mlx]) expand cleanly in wheel METADATA so
    # actuator.engine.requirements(...) never sees an unexpanded actuator-train[trl].
    mlx_reqs = [
        line for line in metadata.splitlines() if line.startswith("Requires-Dist:") and "extra == 'mlx'" in line
    ]
    assert all("actuator-train" not in line for line in mlx_reqs), mlx_reqs
    for must in ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "mlx-lm"):
        assert any(line.startswith(f"Requires-Dist: {must}") for line in mlx_reqs), (must, mlx_reqs)

    # Probe packs data
    expected_packs = {
        str(p.relative_to(REPO))
        for p in (REPO / "actuator" / "probes" / "packs").rglob("*")
        if p.suffix in PACK_DATA_SUFFIXES
    }
    assert expected_packs, "no probe-pack data files found at all"
    assert not (expected_packs - names), f"wheel missing probe packs: {sorted(expected_packs - names)}"

    # Production 31-recipe YAML catalog shipped via force-include
    assert "actuator/recipes/catalog_data/index.json" in names
    catalog_yamls = {
        "actuator/recipes/catalog_data/" + str(p.relative_to(REPO / "recipes" / "catalog"))
        for p in (REPO / "recipes" / "catalog").rglob("*.yaml")
    }
    assert len(catalog_yamls) >= 30, f"expected 30+ catalog YAMLs, got {len(catalog_yamls)}"
    assert not (catalog_yamls - names), f"wheel missing catalog YAMLs: {sorted(catalog_yamls - names)}"

    # Frontend build sources stay in git and are excluded from the runtime wheel
    web_sources = sorted(n for n in names if n.startswith("actuator/ui/web/"))
    assert not web_sources, f"wheel should exclude actuator/ui/web/ sources: {web_sources[:5]}"

    # Core packages and static assets
    assert "actuator/cli/agent_docs.py" in names
    assert "actuator/control/__init__.py" in names
    for package in ("server", "search", "ui/static", "examples"):
        files = {
            str(p.relative_to(REPO))
            for p in (REPO / "actuator" / package).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        }
        assert files, f"no files under actuator/{package} at all"
        missing_files = sorted(files - names)
        assert not missing_files, f"the wheel builds without actuator/{package}: {missing_files}"


def test_catalog_resolves_from_wheel_catalog_data_outside_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_catalog() and fetch_catalog() resolve packaged catalog_data from any cwd."""
    site_pkg = tmp_path / "site-packages" / "actuator" / "recipes"
    site_pkg.mkdir(parents=True)
    fake_module = site_pkg / "catalog.py"
    fake_module.write_text("# packaged module location\n", encoding="utf-8")
    shutil.copytree(REPO / "recipes" / "catalog", site_pkg / "catalog_data")

    unrelated_cwd = tmp_path / "unrelated-workdir"
    unrelated_cwd.mkdir()
    monkeypatch.delenv(recipe_catalog.CATALOG_DIR_ENV, raising=False)
    monkeypatch.setattr(recipe_catalog, "__file__", str(fake_module))
    monkeypatch.chdir(unrelated_cwd)

    root = recipe_catalog.catalog_root()
    assert root == site_pkg / "catalog_data"

    entries = recipe_catalog.list_catalog()
    assert len(entries) >= 31

    copied = recipe_catalog.fetch_catalog("sft/qwen3-4b-qlora", dest=unrelated_cwd / "picked.yaml")
    assert copied.is_file()
    assert "Qwen/Qwen3-4B" in copied.read_text(encoding="utf-8")

    direct = recipe_catalog.fetch_catalog("qwen3-4b-qlora")
    assert direct.is_file()
    assert direct.is_relative_to(site_pkg / "catalog_data")
