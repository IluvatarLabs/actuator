"""``actuator validate`` — read-only recipe validation without loading torch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from actuator.cli._main import EXIT_OK, EXIT_REFUSED, main

DATA = Path(__file__).resolve().parents[2] / "examples" / "data"

VALID_RECIPE = f"""\
run:
  id: sft-validate
  seed: 42
model: Qwen/Qwen3-4B
quantization: nf4
lora:
  r: 16
  alpha: 16
  dropout: 0.0
  targets: all-linear
transform:
  kind: sft
  dataset: {DATA / "tiny-sft.jsonl"}
budget:
  epochs: 1
training:
  engine: actuator
  learning_rate: 2e-4
  max_length: 2048
eval_mode: fast
strict_gate: false
export_mode: adapter
control:
  safety:
    nan_guard: true
  preserve:
    kl_coef: 0.05
report: runs/sft-validate/
"""


def write(tmp_path: Path, text: str, name: str = "r.yaml") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_validate_renders_clean_v2_recipe_summary(tmp_path: Path, capsys) -> None:
    assert main(["validate", write(tmp_path, VALID_RECIPE)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Qwen/Qwen3-4B" in out
    assert "eval mode" in out and "fast" in out
    assert "export mode" in out and "adapter" in out
    assert "valid" in out


def test_validate_refuses_missing_or_malformed_recipe(tmp_path: Path, capsys) -> None:
    assert main(["validate", str(tmp_path / "missing.yaml")]) == EXIT_REFUSED
    assert "no such file" in capsys.readouterr().err

    bad = write(tmp_path, "- just a list\n", name="bad.yaml")
    assert main(["validate", bad]) == EXIT_REFUSED
    assert "mapping" in capsys.readouterr().err


def test_validate_reaches_a_verdict_without_importing_torch(tmp_path: Path) -> None:
    """Checking a recipe on a laptop with no trainer stack must stay zero-torch."""
    path = write(tmp_path, VALID_RECIPE)
    program = (
        "import sys\n"
        "from actuator.cli import main\n"
        f"code = main(['validate', {path!r}])\n"
        "heavy = sorted(m for m in ('torch','transformers','trl','datasets') "
        "if m in sys.modules)\n"
        "print('CODE=%d HEAVY=%s' % (code, ','.join(heavy)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    verdict = [ln for ln in result.stdout.splitlines() if ln.startswith("CODE=")]
    assert verdict, result.stdout + result.stderr
    assert verdict[0] == "CODE=0 HEAVY=", f"validate pulled in a trainer stack: {verdict[0]}"
