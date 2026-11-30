"""`actuator.core` is stdlib-only — enforced, not asserted in a docstring.

A project rule: the kernel imports nothing outside the standard library. The check is
a static AST scan of every file in ``actuator/core`` against an explicit stdlib
allowlist, which catches an import that exists but is never executed (a lazy import
inside a function, a ``TYPE_CHECKING`` block, ``importlib``).

WHY this matters enough to test: a control package that forces ``import torch`` on
every consumer, by re-exporting something torch-dependent, makes its control math
untestable without a GPU stack.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parent.parent / "actuator" / "core"

#: Every module actuator.core may import. Additions are a design decision.
STDLIB_ALLOWLIST = frozenset(
    {
        "__future__",
        "abc",
        "collections",
        "collections.abc",
        "contextlib",
        "copy",
        "dataclasses",
        "enum",
        "functools",
        "itertools",
        "json",
        "logging",
        "math",
        "numbers",
        "operator",
        "random",
        "statistics",
        "typing",
    }
)


def _core_files() -> list[Path]:
    files = sorted(CORE.rglob("*.py"))
    assert files, f"no python files found under {CORE}"
    return files


def _top_level(module: str) -> str:
    return module.split(".")[0]


def _resolve_relative(path: Path, level: int, module: str | None) -> str:
    """Absolute dotted name for an import inside ``actuator/core``.

    ``level == 0`` is already absolute. Otherwise ``actuator/core/x.py`` has package
    ``actuator.core``; level 1 means that package, level 2 means ``actuator``, and
    so on.
    """
    if not level:
        return module or ""
    package = ["actuator", "core"]
    if path.parent != CORE:                      # nested subpackage, if one appears
        package += list(path.parent.relative_to(CORE).parts)
    base = package[: len(package) - (level - 1)] if level > 1 else package
    if not base:
        return module or ""
    return ".".join(base + ([module] if module else []))


@pytest.mark.parametrize("path", _core_files(), ids=lambda p: p.name)
def test_core_file_imports_only_stdlib_or_actuator_core(path: Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    offenders: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            # Relative imports are not skipped: relative does not imply intra-core.
            # `from ..sensors import kl` inside actuator/core/x.py resolves to
            # actuator.sensors, so the level is resolved.
            names = [_resolve_relative(path, node.level, node.module)]
        else:
            continue

        for name in names:
            if name.startswith("actuator.core") or name == "actuator.core":
                continue
            if name in STDLIB_ALLOWLIST or _top_level(name) in STDLIB_ALLOWLIST:
                continue
            if name.startswith("actuator."):
                offenders.append(
                    f"{name} (core may not import other actuator packages — "
                    f"the dependency arrow points inward)"
                )
                continue
            offenders.append(name)

    assert not offenders, (
        f"{path.relative_to(CORE.parent.parent)} imports outside the stdlib allowlist: "
        f"{sorted(set(offenders))}"
    )


CONTRACT = Path(__file__).resolve().parent.parent / "actuator" / "contract"
ACTUATOR = Path(__file__).resolve().parent.parent / "actuator"


def _contract_files() -> list[Path]:
    files = sorted(CONTRACT.rglob("*.py"))
    assert files, f"no python files found under {CONTRACT}"
    return files


def _package_of(path: Path) -> list[str]:
    """The dotted package a file lives in, e.g. ``['actuator', 'contract']``."""
    parts = list(path.resolve().relative_to(ACTUATOR.parent).parts[:-1])
    return parts


def _resolve_relative_anywhere(path: Path, level: int, module: str | None) -> str:
    """Absolute dotted name for a relative import in **any** actuator package.

    ``_resolve_relative`` above is hardcoded to ``actuator/core``; this is the same
    arithmetic for the rest of the tree, so the boundary tests below see relative
    imports too.
    """
    if not level:
        return module or ""
    package = _package_of(path)
    base = package[: len(package) - (level - 1)] if level > 1 else package
    if not base:
        return module or ""
    return ".".join(base + ([module] if module else []))


def _imports_of(path: Path) -> set[str]:
    """Every module this file imports, **including relative and dynamic forms**.

    A scan that gates on ``node.module and not node.level`` discards every relative
    import — and a relative import is the *most* idiomatic way a contributor would
    write the violation these tests exist to catch. Such a scan misses
    ``from ..adapters.trl.host import TRLHost`` in the contract,
    ``from ...core.pi import PINode`` in an adapter, and
    ``importlib.import_module(...)`` and ``__import__(...)`` with a literal
    argument. This resolves the level (as the core scan does) and reads the two
    dynamic spellings when their argument is a constant. A computed dynamic import
    is still invisible to any AST scan.
    """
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


def _dynamic_import_target(node: ast.Call) -> str | None:
    """``importlib.import_module("x")`` / ``__import__("x")`` -> ``"x"``."""
    func = node.func
    is_dynamic = (isinstance(func, ast.Name) and func.id == "__import__") or (
        isinstance(func, ast.Attribute) and func.attr == "import_module"
    )
    if not is_dynamic or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def test_nothing_in_core_or_contract_imports_an_adapter_or_a_sensor():
    """**The dependency arrow points outward, never back.**

    Adapters and sensors are allowed to import the contract. The reverse would make
    the contract un-importable without torch and would let a host convention leak
    back into the surface every host shares — the mechanism by which a codebase
    grows incompatible host conventions.

    This is also the rule that decides where the qualification gate lives:
    preflight enforces it and the contract may not reach into ``actuator/sensors``,
    so ``check_gate`` is defined in ``actuator.contract.qualify`` and only
    re-exported by ``actuator.sensors.qualify``.
    """
    offenders: list[str] = []
    for path in (*_core_files(), *_contract_files()):
        for name in _imports_of(path):
            if name.startswith(("actuator.adapters", "actuator.sensors")):
                offenders.append(f"{path.name} -> {name}")
    assert not offenders, f"the dependency arrow was reversed: {sorted(offenders)}"


def test_no_adapter_reaches_past_the_contract_into_the_kernel():
    """A project rule: *hosts never import ``actuator/core`` directly; everything
    crosses ``actuator/contract``.*

    This is the rule that makes ``actuator/adapters`` a legal home for the TRL
    adapter at all (adapters live outside ``contract`` because ``contract`` must
    stay stdlib-pure). That placement is only safe while this holds.
    """
    adapters = ACTUATOR / "adapters"
    if not adapters.exists():  # pragma: no cover - the adapters package always ships
        pytest.skip("no adapters package")
    offenders: list[str] = []
    for path in sorted(adapters.rglob("*.py")):
        for name in _imports_of(path):
            if name == "actuator.core" or name.startswith("actuator.core."):
                offenders.append(f"{path.relative_to(ACTUATOR)} -> {name}")
    assert not offenders, (
        f"adapter(s) reached into the kernel: {sorted(offenders)}. Everything a host "
        f"needs crosses actuator/contract; an adapter that imports the kernel starts a "
        f"second host convention."
    )


#: Which third-party distributions each actuator package may import. **Any package
#: not listed gets the empty set**, so a new package is stdlib-pure until somebody
#: writes down why it is not — which is the property that makes this table a
#: decision record rather than a rubber stamp.
#:
#: Actuator adopts prime-rl's pydantic config pattern; the dependency enters through
#: the *config surface* and nothing else, so
#: `actuator/audit` (receipts) and `actuator/probes` (probe packs) deliberately do
#: not appear here. That is what makes `actuator explain` runnable with no ML stack
#: and what keeps a receipt readable by anything that can read JSON.
THIRD_PARTY_SANCTIONS: dict[str, frozenset[str]] = {
    # The memory estimate reads a model's config.json through huggingface_hub, which
    # reaches an install only via transformers in [trl]; the import is inside
    # `recipes/memory.py`'s `read_config` and answered by name when absent, so the base
    # install still imports actuator.recipes. Narrowed to that one file by
    # `test_only_the_memory_estimate_imports_huggingface_hub`.
    "recipes": frozenset({"pydantic", "yaml", "huggingface_hub"}),
    # `actuator doctor` reads the model cache through
    # huggingface_hub, inside the command, and names it when absent.
    "cli": frozenset({"pydantic", "yaml", "huggingface_hub"}),
    # The web app's model search, cache listing and token field go through the Hub
    # client, imported inside the route that needs it.
    "server": frozenset({"huggingface_hub"}),
    # The merge door imports mergekit from the `[merge]` extra and reads the user's
    # mergekit YAML as is; refusal removal runs heretic as a separate program.
    "doors": frozenset({"mergekit", "yaml"}),
    # The data step reads Parquet through pyarrow, which reaches an install only via
    # `datasets` in [trl]; the import is inside the reader and refused by name when
    # absent, so the base install still imports actuator.data. `datasets` itself reads a
    # Hub dataset (`rows.hub_rows`), imported there at the data step and refused by name
    # when absent. huggingface_hub: the data step asks the Hub whether the dataset can be
    # read before datasets loads it (`rows.load_hub`); it reaches an install only via
    # datasets in [trl], imported there and refused by name when absent.
    # Documents become text through markitdown (the `[documents]` extra) and
    # near-duplicates are found with datasketch, each imported inside its function.
    # trl and PIL, both in [trl]: the data step lists a container task set's tasks by asking
    # TRL's `HarborSpec` (`rows._task_set`), and opens each image a row names to learn that it is
    # one (`rows._image`, Pillow); each is imported inside the function that needs it and refused
    # by name when absent, so the base install still imports actuator.data.
    "data": frozenset(
        {"pyarrow", "datasets", "huggingface_hub", "markitdown", "datasketch", "trl", "PIL"}
    ),
    "adapters": frozenset({"torch", "transformers", "trl", "datasets", "accelerate"}),
    # The `cuda` extra's Liger enters in two places, each imported inside a function. The
    # appliance's lever check (`liger_unavailable`, asked by `_refuse_unavailable_levers` and
    # by `train`'s presets) imports it only when `training.use_liger_kernel` is on, to read
    # the model types Liger patches, the way `lmformatenforcer` enters for
    # grammar. The
    # gate's held-out scorer on CUDA (`measure._fused_completion_nll`) tries Liger's
    # fused linear cross-entropy and falls back to the unfused `measure.completion_nll`
    # where Liger does not import. Ordinary [trl] installs never import it. The
    # `unsloth` extra enters through the
    # unsloth engine's loader alone (`unsloth.load`, in the process whose first import is
    # unsloth), and huggingface_hub fetches the pinned snapshot vLLM loads by path there,
    # because Unsloth 2026.10.8 drops the revision under vLLM.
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
            # Quantization-aware training on the TRL engine (torchao's prepare and convert).
            "torchao",
            # The actuator engine's fast path (`adapters/trl/fastpath`), each imported inside
            # the function that needs it, so the package imports with neither installed:
            # bitsandbytes for a 4-bit base's stored weight and its own dequantization (the
            # `cuda` extra), triton for the fast path's own kernels (it comes with torch on
            # Linux).
            "bitsandbytes",
            "triton",
            # The `harbor` extra: imported in the function, after the check that names it absent.
            "harbor",
        }
    ),
    # The Mac engine runs mlx-lm as a child process and imports none of it. mlx-lm takes
    # no revision (`mlx_lm/lora.py:348-352`, 0.32.2), so the engine passes it the pinned
    # snapshot huggingface_hub fetches, and reads the pinned config.json the same way.
    "adapters/mlx": frozenset({"huggingface_hub"}),
    # `export --vllm` runs this package's runner by path
    # with the `--with-llmcompressor` environment's Python, which alone imports llm-compressor,
    # inside `main()` (Unsloth's route for the same export).
    "adapters/llmcompressor": frozenset({"llmcompressor", "transformers"}),
    # Native runtime generation uses an optional LM Format Enforcer hook
    # only when a grammar was explicitly requested. Keep this dependency in the
    # inference adapter; core, contracts and plain generation do not need it.
    "adapters/inference": frozenset({"torch", "transformers", "lmformatenforcer"}),
    "sensors": frozenset({"torch"}),
    # `actuators` is in the torch tier beside `sensors`. The torchao export (through
    # transformers' TorchAoConfig) and `actuator push` (the Hub client) are each imported
    # inside the function that runs it.
    "actuators": frozenset({"torch", "torchao", "transformers", "huggingface_hub"}),
    # Build tooling, not library code: the probe-pack extraction scripts run once,
    # by hand, and their *output* is what ships. `pyarrow` reads the source parquet.
    # The sanction is safe only because nothing importable ever reaches them.
    "probes/_extract": frozenset({"pyarrow"}),
    # The slow task sensor. The module loads without the optional package;
    # run_lm_eval dynamically imports it only when no injected runner is supplied.
    "eval": frozenset({"lm_eval"}),
    # The best-model engine (Actuator
    # DRIVES an HPO engine, it builds none). `actuator/search` is stdlib at import;
    # optuna (the `[search]` extra) is imported only inside the function that runs
    # a study, and refused by name when absent. Its config document (`SearchSpec`)
    # lives in `actuator/recipes/search.py`, because pydantic/yaml are sanctioned
    # only for `recipes` and `cli` above -- the search package itself gets no
    # pydantic/yaml grant.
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
    """The same narrowing for the ``recipes`` row: huggingface_hub reaches an install only
    with ``[trl]``, and the base install (pydantic and pyyaml) must import every recipes
    module, so the grant is safe only while one file uses it, inside a function."""
    offenders = sorted(
        str(path.relative_to(ACTUATOR))
        for path in (ACTUATOR / "recipes").rglob("*.py")
        if path.name != "memory.py"
        and any(name.startswith("huggingface_hub") for name in _imports_of(path))
    )
    assert not offenders, (
        f"{offenders} import huggingface_hub. It enters actuator/recipes for the memory "
        f"estimate's config read alone; elsewhere it breaks the base install."
    )

def _third_party_imports(path: Path) -> set[str]:
    """Imports that are neither stdlib nor actuator — i.e. real dependencies."""
    out: set[str] = set()
    for name in _imports_of(path):
        top = _top_level(name)
        if not top or top == "actuator" or top in sys.stdlib_module_names:
            continue
        out.add(top)
    return out


@pytest.mark.parametrize(
    "path", _actuator_files(), ids=lambda p: str(p.relative_to(ACTUATOR))
)
def test_third_party_imports_stay_inside_their_sanctioned_package(path: Path):
    """A dependency is a decision, and it is scoped to the package that made it.

    ``sys.stdlib_module_names`` decides what is stdlib rather than a hand-kept
    allowlist, so this check cannot rot as the tree grows: a package added without
    a row in :data:`THIRD_PARTY_SANCTIONS` is stdlib-pure by default and the test
    says so on the day the first import lands, not months later.
    """
    allowed = _sanction_for(path)
    offenders = sorted(_third_party_imports(path) - allowed)
    assert not offenders, (
        f"{path.relative_to(ACTUATOR.parent)} imports {offenders}, which is not "
        f"sanctioned for this package (allowed here: {sorted(allowed) or 'stdlib only'}). "
        f"Add a row to THIRD_PARTY_SANCTIONS with the reason, or move the code."
    )


def test_the_base_dependencies_are_exactly_what_pyproject_declares():
    """The table above and the distribution metadata state one fact.

    A sanction for a package that is not installed is a rule about nothing, and a
    dependency in ``pyproject.toml`` that no sanction mentions is a dependency
    nobody scoped.
    """
    import tomllib

    data = tomllib.loads((ACTUATOR.parent / "pyproject.toml").read_text())
    declared = {
        re.split(r"[<>=!\[ ]", d)[0].strip().lower()
        for d in data["project"]["dependencies"]
    }
    assert declared == {"pydantic", "pyyaml"}, declared
    sanctioned = set().union(*(THIRD_PARTY_SANCTIONS[p] for p in ("recipes", "cli")))
    # pyyaml is imported as `yaml`; the distribution name and the module name differ,
    # which is precisely the kind of mismatch a hand-written pair of lists hides.
    # huggingface_hub is the optional import above, not a base dependency.
    assert sanctioned - {"huggingface_hub"} == {"pydantic", "yaml"}, sanctioned
