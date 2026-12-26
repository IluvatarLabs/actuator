"""Packaged evaluation data: prompts, probes and word lists, read once."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=None)
def load_eval_pack(name: str) -> Any:
    return json.loads(Path(__file__).with_name(f"{name}.json").read_text(encoding="utf-8"))


def load_prompt(name: str) -> str:
    """One prompt of ``judge_prompts.json``, where each is stored as a list of lines."""
    return "\n".join(load_eval_pack("judge_prompts")[name])
