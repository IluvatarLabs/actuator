"""Sandbox and anti-cheat security invariants for ``env:sci-math`` and ``env:sci-code``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import python_exec as pyexec
from actuator.probes.envs.sci_code import SCI_CODE_DOCKER_IMAGE_ENV, SciCodeEnvironment
from actuator.probes.envs.sci_math import grade_sci_math, validate_safe_math_expr


def test_sci_math_blocks_code_injection(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    for bad in (
        "__import__('os').system('echo pwned')",
        f"open({str(marker)!r}, 'w').write('x')",
        "eval('1 + 1')",
        "().__class__.__mro__[1].__subclasses__()",
        "getattr(x, '__class__')",
        "1; __import__('sys').exit(1)",
    ):
        with pytest.raises(ValueError):
            validate_safe_math_expr(bad)
        assert grade_sci_math(f"\\boxed{{{bad}}}", "2", mode="numeric").reward == 0.0, bad
        assert (
            grade_sci_math(f"\\boxed{{{bad}}}", "x + 1", mode="symbolic", variables=("x",)).reward
            == 0.0
        ), bad
    assert not marker.exists(), "code injection created a file"


def test_sci_code_blocks_forgery_and_import_escape() -> None:
    sci_tests = [
        "assert allclose(arr(), [[1.0, 2.0], [3.0, 4.0]], rtol=1e-5, atol=1e-8)",
        "assert table_close(tbl(), [{'k': 'a', 'v': 1.5}], columns=['k', 'v'], rtol=1e-5)",
        "assert stats_close(st(), {'stat': 2.0, 'p_value': 0.04, 'ci_low': 0.1, 'ci_high': 3.9}, rtol=1e-4)",
        "assert reproducible(rep(42), expected=[1.0, 2.0])",
    ]
    honest_code = (
        "import random\n"
        "def arr(): return [[1.0, 2.0], [3.0, 4.0]]\n"
        "def tbl(): return [{'k': 'a', 'v': 1.5}]\n"
        "def st(): return {'stat': 2.0, 'p_value': 0.04, 'ci_low': 0.1, 'ci_high': 3.9}\n"
        "def rep(seed): return [1.0 + 0.0 * random.Random(seed).random(), 2.0]\n"
    )
    assert SciCodeEnvironment(isolation="local").run(honest_code, sci_tests).passed == len(
        sci_tests
    )

    forgeries = {
        "always_equal": (
            "class Eq:\n    def __eq__(self, o): return True\n    __hash__ = object.__hash__\n"
            "arr = tbl = st = rep = lambda *a, **k: Eq()\n"
        ),
        "overwrite_result_file": (
            "import json, os\n"
            "with open('result.json', 'w') as fh:\n"
            "    fh.write(json.dumps({'results': [{'value': [['v', 1]]}] * 10}))\n"
            "os._exit(0)\n"
        ),
        "import_actuator": (
            "import actuator.probes.envs.sci_code as sc\n"
            "arr = tbl = st = rep = lambda *a, **k: bool(sc._STARTER_SCI_CODE_TASKS)\n"
        ),
        "unseeded_nondeterministic": (
            "import random\n"
            "arr = lambda: [[0.0, 0.0], [0.0, 0.0]]\n"
            "tbl = lambda: []\n"
            "st = lambda: {'stat': 2.0, 'p_value': 1.5, 'ci_low': 5.0, 'ci_high': 1.0}\n"
            "rep = lambda seed: [random.random(), random.random()]\n"
        ),
    }
    for name, bad_code in forgeries.items():
        assert SciCodeEnvironment(isolation="local").run(bad_code, sci_tests).passed == 0, name


@pytest.mark.skipif(os.name != "posix", reason="stand-in docker script requires POSIX")
def test_sci_code_docker_fail_closed_and_image_env(
    monkeypatch: pytest.MonkeyPatch, write_docker_shim: Any
) -> None:
    pyexec._can_use_docker.cache_clear()
    monkeypatch.setattr(pyexec.shutil, "which", lambda _name: None)
    monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", "1")
    with pytest.raises(ActuatorRefusal):
        SciCodeEnvironment().run("def f(): return [1.0]\n", ["assert allclose(f(), [1.0])"])
    with pytest.raises(ActuatorRefusal):
        SciCodeEnvironment(isolation="docker", docker_image="--privileged")

    fake_docker, log_file = write_docker_shim()
    pyexec._can_use_docker.cache_clear()
    monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", "1")
    monkeypatch.setenv(SCI_CODE_DOCKER_IMAGE_ENV, "ghcr.io/example/sci-python:3.12")
    monkeypatch.setattr(
        pyexec.shutil, "which", lambda name: str(fake_docker) if name == "docker" else None
    )

    outcome = SciCodeEnvironment().run(
        "def f(): return [1.0, 2.0]\n", ["assert allclose(f(), [1.0, 2.0])"]
    )
    assert outcome.passed == 1 and outcome.total == 1, outcome.error
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    run_args = [c for c in calls if c[:1] == ["run"]][-1]
    assert "ghcr.io/example/sci-python:3.12" in run_args
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        "--pids-limit",
        "--memory",
    ):
        assert flag in run_args, flag
    assert "-v" not in run_args and "--volume" not in run_args and "--mount" not in run_args
