"""Cached loader for packaged built-in RL environment task data."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=None)
def load_env_pack(name: str) -> Any:
    return json.loads(
        (Path(__file__).resolve().parent / "envs" / f"{name}.json").read_text(encoding="utf-8")
    )
