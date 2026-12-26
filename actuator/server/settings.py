# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The server's saved settings: working offline, where files are kept, and what is unlocked."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator import errors
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.server.cli import runtime_dir

_VARIABLES = {
    "offline": ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"),
    "models_folder": ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"),
    "runs_folder": ("ACTUATOR_HOME",),
    "allow_abliteration": ("ACTUATOR_ALLOW_ABLITERATION",),
    "allow_vocab_trim": ("ACTUATOR_ALLOW_VOCAB_TRIM",),
    "allow_mcp": ("ACTUATOR_ALLOW_MCP",),
}
_KEEPS = {"models_folder": "downloaded models", "runs_folder": "projects"}
ABLITERATION_LOCKED_REASON = (
    "Refusal removal (abliteration) is locked by default. Enable Allow Refusal Removal in "
    "Settings -> For Experts to use it."
)
VOCAB_TRIM_LOCKED_REASON = (
    "Vocabulary trimming is locked by default because it drops unused words from the model's "
    "vocabulary, so the model can no longer output removed words on unrelated topics. Enable "
    "Allow Vocabulary Trimming in Settings -> For Experts to use it."
)
_started: dict[Path, dict[str, dict[str, Any]]] = {}


def path() -> Path:
    return runtime_dir().parent / "settings.json"


def _saved() -> dict[str, Any]:
    where = path()
    try:
        kept = json.loads(where.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Actuator's settings file {where} could not be read ({exc}); fix it or remove it."
        ) from None
    if not isinstance(kept, dict):
        said = f"Actuator's settings file {where} does not hold settings; fix or remove it."
        raise ActuatorRefusal(said)
    return {name: kept[name] for name in _VARIABLES if kept.get(name) is not None}


def _set_by(name: str) -> str | None:
    return next((variable for variable in _VARIABLES[name] if os.environ.get(variable)), None)


def _on(variable: str) -> bool:
    return os.environ.get(variable, "").strip().upper() in ("1", "ON", "YES", "TRUE")


def allowed(name: str) -> bool:
    """Whether an ``allow_`` setting is on; it counts at once, without a restart."""
    variable = _set_by(name)
    return _on(variable) if variable else bool(_saved().get(name, False))


def abliteration_allowed() -> bool:
    return allowed("allow_abliteration")


def vocab_trim_allowed() -> bool:
    return allowed("allow_vocab_trim")


def mcp_allowed() -> bool:
    return allowed("allow_mcp")


def apply(root: str | None) -> None:
    """Start with the saved settings that no variable or ``--root`` decides instead."""
    chosen = _saved()
    started = {}
    for name in ("offline", *_KEEPS):
        set_by = "--root" if name == "runs_folder" and root is not None else _set_by(name)
        value = chosen.get(name) if set_by is None else None
        missing = name in _KEEPS and value is not None and not Path(value).is_dir()
        if value and not missing:
            os.environ[_VARIABLES[name][0]] = "1" if name == "offline" else value
        if name == "offline" and value:
            os.environ[errors.OFFLINE_SET_IN] = "Settings"
        started[name] = {"set_by": set_by, "missing": missing, "applied": value}
    _started[path().resolve()] = started


def offline_now() -> bool:
    try:
        from huggingface_hub import constants
    except ImportError:
        return any(_on(variable) for variable in _VARIABLES["offline"])
    return bool(constants.HF_HUB_OFFLINE)


def _models_now() -> str:
    try:
        from huggingface_hub import constants
    except ImportError:
        cache = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
        hub = Path(os.environ.get("HF_HOME") or f"{cache}/huggingface") / "hub"
        given = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
        return os.path.expandvars(os.path.expanduser(given or hub))
    return str(constants.HF_HUB_CACHE)


def state(root: Path, *, flags: Mapping[str, str]) -> dict[str, Any]:
    """Each setting's value, the one saved, what decides it, and whether it waits for a restart.
    ``flags`` are the command-line flags that turn a setting on."""
    chosen = _saved()
    started = _started.get(path().resolve(), {})
    now = {"offline": offline_now(), "models_folder": _models_now(), "runs_folder": str(root)}
    shown = {}
    for name in _VARIABLES:
        saved = chosen.get(name)
        shown[name] = {"saved": saved, "missing": False, "pending": False}
        if name not in now:
            flag = flags.get(name)
            shown[name] |= {"value": bool(flag) or allowed(name), "set_by": flag or _set_by(name)}
            continue
        begun = started.get(name, {"set_by": _set_by(name), "missing": False, "applied": None})
        applied = begun["applied"]
        same = bool(saved) == bool(applied) if name == "offline" else saved in (applied, now[name])
        shown[name] |= {
            "value": now[name],
            "set_by": begun["set_by"],
            "missing": begun["missing"],
            "pending": begun["set_by"] is None and not same,
        }
    return shown


def _folder(name: str, given: Any) -> str:
    """A folder that files can be kept in; one for projects holds nobody else's files."""
    if not isinstance(given, str) or not given.strip():
        raise ActuatorRefusal(f"Give the folder to keep {_KEEPS[name]} in.")
    folder = Path(given.strip()).expanduser()
    if not folder.is_absolute():
        said = f"Give the whole path of the folder, from the top: {given} is not."
        raise ActuatorRefusal(said)
    if not folder.exists():
        raise ActuatorRefusal(f"There is no folder at {folder}. Choose a folder that exists.")
    if not folder.is_dir():
        raise ActuatorRefusal(f"{folder} is a file, not a folder. Choose a folder.")
    try:
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError:
        said = f"Actuator cannot write in {folder}. Choose a folder you can write to."
        raise ActuatorRefusal(said) from None
    ours = (folder / ".serve.lock").exists() or (folder / "jobs.sqlite3").exists()
    others = not ours and any(entry.name != ".DS_Store" for entry in folder.iterdir())
    if name == "runs_folder" and others:
        raise ActuatorRefusal(
            f"{folder} holds other files; choose an empty folder, or one with projects in it."
        )
    return str(folder.resolve())


def save(changes: dict[str, Any], root: Path, *, flags: Mapping[str, str]) -> dict[str, Any]:
    """Save ``changes``, None to go back to the default, and return the settings after them."""
    unknown = sorted(changes.keys() - _VARIABLES.keys())
    if unknown:
        said = f"{', '.join(unknown)}: not a setting; the settings are {', '.join(_VARIABLES)}."
        raise ActuatorRefusal(said)
    current = state(root, flags=flags)
    chosen = _saved()
    for name, value in changes.items():
        set_by = current[name]["set_by"]
        if set_by:
            raise ActuatorRefusal(f"{set_by} decides this; change it where the server is started.")
        if name not in _KEEPS and value is not None and not isinstance(value, bool):
            raise ActuatorRefusal(f"{name} is true or false.")
        chosen[name] = _folder(name, value) if name in _KEEPS and value is not None else value
    atomic_write_json(path(), {k: v for k, v in chosen.items() if v is not None}, indent=2)
    return state(root, flags=flags)
