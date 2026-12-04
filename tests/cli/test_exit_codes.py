"""The CLI's exit codes: a defect in Actuator is a crash (3), never a refusal (2).

``1`` is deliberately unused: if a blocked ship-gate and an uncaught ``TypeError``
both exited ``1``, they would be the same event to CI, and ``actuator run r.yaml &&
deploy`` could not distinguish "the gate said no" from "the tool fell over".
"""

from __future__ import annotations

from pathlib import Path

import yaml

from actuator.cli._main import EXIT_CRASH, main

DATA = Path(__file__).resolve().parents[2] / "examples" / "data"

RECIPE: dict = {
    "run": {"id": "exit-code-test", "seed": 42},
    "model": "Qwen/Qwen3-4B",
    "transform": {"kind": "sft", "dataset": str(DATA / "tiny-sft.jsonl")},
    "budget": {"steps": 4},
    "eval_mode": "fast",
    "export_mode": "adapter",
    "report": "out/",
}


def write(tmp_path: Path, **over) -> str:
    payload = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in RECIPE.items()}
    payload.update(over)
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return str(path)


def test_an_internal_defect_exits_crash_and_prints_its_traceback(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """A ``KeyError`` injected into a handler exits 3 and prints its traceback."""
    from actuator.cli import _main

    def boom(_args):
        raise KeyError("internal_bug_key")

    monkeypatch.setitem(_main.__dict__, "_cmd_validate", boom)
    code = main(["validate", write(tmp_path)])
    captured = capsys.readouterr()
    assert code == EXIT_CRASH
    assert "Traceback" in captured.err, "the traceback is printed, not swallowed"
    assert "INTERNAL ERROR" in captured.err
    assert "verdict is UNKNOWN" in captured.err
