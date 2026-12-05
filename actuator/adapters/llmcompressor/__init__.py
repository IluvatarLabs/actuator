"""llm-compressor's formats for vLLM (``actuator export --vllm SCHEME``), run in llm-compressor's
own environment: :mod:`actuator.adapters.llmcompressor.runner` is the program that environment's
Python runs. Nothing in Actuator's own process imports llm-compressor."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["python"]


def python() -> Path:
    """The Python interpreter in llm-compressor's installer-made environment:
    ``Scripts/python.exe`` on Windows, ``bin/python`` on POSIX."""
    base = Path(sys.prefix) / "llm-compressor"
    return base / "Scripts" / "python.exe" if os.name == "nt" else base / "bin" / "python"
