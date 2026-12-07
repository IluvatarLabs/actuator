"""Import boundary and dependency hygiene tests.

Enforces three architectural invariants:

1. Pure-stdlib control modules (``adaptive``)
   import nothing outside the Python standard library.
2. ``actuator/control`` never imports other ``actuator`` packages and never
   imports ``torch``, ``transformers``, or ``datasets`` at module import time.
3. Third-party imports across the entire ``actuator`` tree stay strictly inside
   the packages explicitly sanctioned in :data:`THIRD_PARTY_SANCTIONS`.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ACTUATOR = Path(__file__).resolve().parent.parent / "actuator"
CONTROL = ACTUATOR / "control"

STDLIB_ONLY_CONTROL_MODULES = (
    CONTROL / "adaptive.py",
)


def _control_files() -> list[Path]:
    files = sorted(CONTROL.rglob("*.py"))
    assert files, f"no python files found under {CONTROL}"
    return files


def _top_level(module: str) -> str:
    return module.split(".")[0]


def _package_of(path: Path) -> list[str]:
    return list(path.resolve().relative_to(ACTUATOR.parent).parts[:-1])


def _resolve_relative_anywhere(path: Path, level: int, module: str | None) -> str:
    if not level:
        return module or ""
    package = _package_of(path)
    base = package[: len(package) - (level - 1)] if level > 1 else package
    if not base:
        return module or ""
    return ".".join(base + ([module] if module else []))


def _dynamic_import_target(node: ast.Call) -> str | None:
    func = node.func
    is_dynamic = (isinstance(func, ast.Name) and func.id == "__import__") or (
        isinstance(func, ast.Attribute) and func.attr == "import_module"
    )
    if not is_dynamic or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            resolved = (
                node.module or ""
                if not node.level
                else _resolve_relative_anywhere(path, node.level, node.module)
            )
            if resolved:
                found.add(resolved)
        elif isinstance(node, ast.Call):
            name = _dynamic_import_target(node)
            if name:
                found.add(name)
    return found


def _third_party_imports(path: Path) -> set[str]:
    out: set[str] = set()
    for name in _imports_of(path):
        top = _top_level(name)
        if not top or top == "actuator" or top in sys.stdlib_module_names:
            continue
        out.add(top)
    return out


@pytest.mark.parametrize("path", STDLIB_ONLY_CONTROL_MODULES, ids=lambda p: p.name)
def test_stdlib_control_modules_have_no_third_party_imports(path: Path) -> None:
    offenders = sorted(_third_party_imports(path))
    assert not offenders, (
        f"{path.relative_to(ACTUATOR.parent)} must stay stdlib-only, found: {offenders}"
    )


@pytest.mark.parametrize("path", _control_files(), ids=lambda p: p.name)
def test_control_never_imports_other_actuator_packages(path: Path) -> None:
    offenders = sorted(
        name
        for name in _imports_of(path)
        if name.startswith("actuator.") and not name.startswith("actuator.control")
    )
    assert not offenders, (
        f"{path.relative_to(ACTUATOR.parent)} imports outward actuator package(s): {offenders}"
    )


def test_importing_actuator_control_stays_lightweight() -> None:
    """Importing ``actuator.control`` and all submodules must not pull heavy ML stacks."""
    code = (
        "import sys, actuator.control, actuator.control.safety, actuator.control.preserve, "
        "actuator.control.adaptive; "
        "loaded = [m for m in ('torch', 'transformers', 'datasets', 'trl') if m in sys.modules]; "
        "assert not loaded, f'heavy modules imported eagerly: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ACTUATOR.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


#: Which third-party distributions each actuator package may import. Any package
#: not listed gets the empty set (stdlib-only by default).
THIRD_PARTY_SANCTIONS: dict[str, frozenset[str]] = {
    # Lazy optional ML hooks inside functions only; top-level import stays stdlib-only.
    "control": frozenset({"torch", "transformers", "datasets"}),
    "recipes": frozenset({"pydantic", "yaml", "huggingface_hub"}),
    "cli": frozenset({"pydantic", "yaml", "huggingface_hub"}),
    # packaging: the engine add-on reads requirement markers and wheel tags, only where installed.
    "server": frozenset(
        {
            "fastapi",
            "uvicorn",
            "yaml",
            "huggingface_hub",
            "peft",
            "torch",
            "transformers",
            "packaging",
        }
    ),
    "doors": frozenset({"mergekit", "yaml"}),
    "data": frozenset(
        {"pyarrow", "datasets", "huggingface_hub", "markitdown", "datasketch", "trl", "PIL"}
    ),
    "adapters": frozenset({"torch", "transformers", "trl", "datasets", "accelerate", "fla"}),
    "adapters/trl": frozenset(
        {
            "torch",
            "transformers",
            "trl",
            "datasets",
            "accelerate",
            "peft",
            "liger_kernel",
            "unsloth",
            "huggingface_hub",
            "torchao",
            "bitsandbytes",
            "triton",
            "fla",
            "harbor",
            "safetensors",
            "yaml",
        }
    ),
    "adapters/mlx": frozenset({"huggingface_hub"}),
    "adapters/llmcompressor": frozenset({"llmcompressor", "transformers"}),
    "adapters/inference": frozenset({"torch", "transformers", "lmformatenforcer"}),
    "actuators": frozenset({"torch", "torchao", "transformers", "huggingface_hub"}),
    "probes/_extract": frozenset({"pyarrow"}),
    "eval": frozenset({"lm_eval"}),
    "search": frozenset({"optuna"}),
}


def _actuator_files() -> list[Path]:
    files = sorted(ACTUATOR.rglob("*.py"))
    assert files, f"no python files found under {ACTUATOR}"
    return files


def _sanction_for(path: Path) -> frozenset[str]:
    parts = path.resolve().relative_to(ACTUATOR).parts
    for depth in (2, 1):
        key = "/".join(parts[:depth])
        if len(parts) > depth and key in THIRD_PARTY_SANCTIONS:
            return THIRD_PARTY_SANCTIONS[key]
    return frozenset()


def test_only_the_memory_estimate_imports_huggingface_hub() -> None:
    offenders = sorted(
        str(path.relative_to(ACTUATOR))
        for path in (ACTUATOR / "recipes").rglob("*.py")
        if path.name != "memory.py"
        and any(name.startswith("huggingface_hub") for name in _imports_of(path))
    )
    assert not offenders, (
        f"{offenders} import huggingface_hub; only actuator/recipes/memory.py may do so."
    )


@pytest.mark.parametrize(
    "path", _actuator_files(), ids=lambda p: str(p.relative_to(ACTUATOR))
)
def test_third_party_imports_stay_inside_their_sanctioned_package(path: Path) -> None:
    allowed = _sanction_for(path)
    offenders = sorted(_third_party_imports(path) - allowed)
    assert not offenders, (
        f"{path.relative_to(ACTUATOR.parent)} imports {offenders}, which is not "
        f"sanctioned for this package (allowed here: {sorted(allowed) or 'stdlib only'})."
    )


def test_the_base_dependencies_are_exactly_what_pyproject_declares() -> None:
    import tomllib

    data = tomllib.loads((ACTUATOR.parent / "pyproject.toml").read_text())
    declared = {
        re.split(r"[<>=!\[ ]", d)[0].strip().lower()
        for d in data["project"]["dependencies"]
    }
    assert declared == {"pydantic", "pyyaml"}, declared
    sanctioned = set().union(*(THIRD_PARTY_SANCTIONS[p] for p in ("recipes", "cli")))
    assert sanctioned - {"huggingface_hub"} == {"pydantic", "yaml"}, sanctioned
