"""llm-compressor's formats for vLLM (``actuator export --vllm SCHEME``), run in llm-compressor's
own environment: :mod:`actuator.adapters.llmcompressor.runner` is the program that environment's
Python runs. Nothing in Actuator's own process imports llm-compressor."""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["python"]


def python() -> Path:
    """The Python of llm-compressor's own environment beside Actuator, where the installer
    (``--with-llmcompressor``) and the vLLM Quantization add-on put it: ``Scripts\\python.exe``
    on Windows, ``bin/python`` elsewhere (``engine.program``)."""
    from actuator.engine import program

    return program(Path(sys.prefix) / "llm-compressor", "python")
