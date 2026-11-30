"""The import wall — enforced, not asserted.

Load-bearing and CI-enforced: **hosts never import ``actuator/core``;
everything crosses ``actuator/contract``.** Scripts that reach into controller
internals grow incompatible host conventions. An AST scan is the only version of
this rule that survives contact with a deadline. The contract's stdlib-only rule
is checked by ``tests/test_import_purity.py``, not here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACT = ROOT / "actuator" / "contract"

#: The one module in ``actuator/contract`` allowed to touch the kernel: assembly is
#: exactly the act of turning a recipe into core objects, and it happens once.
CORE_IMPORTERS = {"loader.py"}


def _files() -> list[Path]:
    files = sorted(CONTRACT.rglob("*.py"))
    assert files, f"no python files under {CONTRACT}"
    return files


def _imports(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = ["actuator", "contract"]
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                out.append((".".join([*base, node.module or ""]).rstrip("."), node.lineno))
            else:
                out.append((node.module or "", node.lineno))
    return out


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_only_the_loader_reaches_into_the_kernel(path: Path):
    if path.name in CORE_IMPORTERS:
        return
    offenders = [
        (module, lineno)
        for module, lineno in _imports(path)
        if module.startswith("actuator.core")
    ]
    assert not offenders, (
        f"{path.name} imports {offenders} from actuator.core. Assembly is the only "
        f"place the kernel is named ({sorted(CORE_IMPORTERS)}); everything else in "
        f"the contract works against contract types, so a change inside the kernel "
        f"reaches the contract only through assembly."
    )
