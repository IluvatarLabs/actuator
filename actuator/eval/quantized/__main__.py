"""Subprocess entrypoint for ``python -m actuator.eval.quantized vllm-rollouts ...``."""

from __future__ import annotations

import sys
from pathlib import Path

from actuator.eval.quantized._sessions import _VLLM_ROLLOUTS, _vllm_rollouts_child

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != _VLLM_ROLLOUTS:
        raise SystemExit(
            f"usage: python -m actuator.eval.quantized {_VLLM_ROLLOUTS} REQUEST.json RESULT.json"
        )
    _vllm_rollouts_child(Path(sys.argv[2]), Path(sys.argv[3]))
