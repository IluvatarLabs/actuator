# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The person's settings for ``actuator serve``: Offline, the folder downloaded models are kept
in, the folder projects and runs are kept in, whether refusal removal (abliteration) is enabled,
whether vocabulary trimming is enabled, and whether local AI agents (MCP) may connect to
``POST /mcp``.

They are kept in ``settings.json`` beside the server's runtime folder (``cli.runtime_dir``).
``offline``, ``models_folder`` and ``runs_folder`` are read once, when the server starts
(:func:`apply`), as the environment every part of Actuator already reads, before anything reads
it: ``HF_HUB_OFFLINE`` (huggingface_hub reads it when it is imported, and transformers and
datasets read huggingface_hub's), ``HF_HUB_CACHE`` (where huggingface_hub keeps downloaded
models; ``HF_HOME`` is left alone, so the saved Hugging Face sign-in stays where it is) and
``ACTUATOR_HOME`` (``recipes.hardware.home``: the server's jobs, and what each run keeps beside
them). Jobs inherit the server's environment, so the server, chat and every run read one
setting. A variable already set where the server was started, or ``--root``, decides instead of
the file, and is named as what decided it. Changes to those three take effect when the server
starts again. ``allow_abliteration``, ``allow_vocab_trim``, and ``allow_mcp`` (all default
``False``) are read live on every check without a restart (overridden only if
``ACTUATOR_ALLOW_ABLITERATION``, ``ACTUATOR_ALLOW_VOCAB_TRIM``, or ``ACTUATOR_ALLOW_MCP`` is set
in the environment). Nothing
is ever moved, copied or deleted: a folder left behind keeps what it holds, and is listed again
when it is chosen again. A saved folder that is not there when the server starts (a drive not
connected) is not used; the default is, and the setting says so (``missing``).

Stdlib only.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator import errors
from actuator.errors import ActuatorRefusal

__all__ = [
    "ABLITERATION_LOCKED_REASON",
    "VOCAB_TRIM_LOCKED_REASON",
    "abliteration_allowed",
    "apply",
    "mcp_allowed",
    "offline_now",
    "save",
    "state",
    "vocab_trim_allowed",
]

NAMES = (
    "offline",
    "models_folder",
    "runs_folder",
    "allow_abliteration",
    "allow_vocab_trim",
    "allow_mcp",
)
VARIABLES: dict[str, tuple[str, ...]] = {
    "offline": ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"),
    "models_folder": ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"),
    "runs_folder": ("ACTUATOR_HOME",),
    "allow_abliteration": ("ACTUATOR_ALLOW_ABLITERATION",),
    "allow_vocab_trim": ("ACTUATOR_ALLOW_VOCAB_TRIM",),
    "allow_mcp": ("ACTUATOR_ALLOW_MCP",),
}
"""Per setting, the variables that decide it where the server is started (huggingface_hub's own,
``constants.py``; ``HF_HOME`` moves downloaded models with the rest of its folder)."""
ABLITERATION_LOCKED_REASON = (
    "Refusal removal (abliteration) is locked by default. Enable Allow Refusal Removal in "
    "Settings -> For Experts to use it."
)
VOCAB_TRIM_LOCKED_REASON = (
    "Vocabulary trimming is locked by default because it drops unused words from the model's "
    "vocabulary, so the model can no longer output removed words on unrelated topics. Enable "
    "Allow Vocabulary Trimming in Settings -> For Experts to use it."
)
_TRUE = {"1", "ON", "YES", "TRUE"}  # huggingface_hub's ENV_VARS_TRUE_VALUES
_IGNORED = {".DS_Store"}
_LOCK = ".serve.lock"  # jobs.LOCK_NAME: a folder a server has kept jobs in

_started: dict[str, dict[str, Any]] | None = None
"""Per setting, as the server found it when it started (:func:`apply`): ``set_by``, ``missing``
and ``applied`` (the saved value it started with)."""


def path() -> Path:
    from actuator.server.cli import runtime_dir

    return runtime_dir().parent / "settings.json"


def saved() -> dict[str, Any]:
    """The settings the person saved (``{}`` before any is). A file that cannot be read is
    refused, never read as no settings."""
    where = path()
    try:
        data = json.loads(where.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Actuator's settings file {where} could not be read ({exc}); fix it or remove it, "
            f"and Actuator starts with its default settings."
        ) from None
    if not isinstance(data, dict):
        raise ActuatorRefusal(
            f"Actuator's settings file {where} does not hold settings; fix it or remove it."
        )
    return {name: data[name] for name in NAMES if data.get(name) is not None}


def _set_by(name: str) -> str | None:
    return next((variable for variable in VARIABLES[name] if os.environ.get(variable)), None)


def apply(root: str | None) -> None:
    """At the server's start, before anything reads them: each saved setting no variable (or
    ``--root``, given as ``root``) decides becomes its variable in this process's environment,
    which every job inherits; a saved folder that is not there is left out and noted."""
    global _started
    chosen = saved()
    started: dict[str, dict[str, Any]] = {}
    for name in NAMES:
        set_by = "--root" if name == "runs_folder" and root is not None else _set_by(name)
        value = chosen.get(name) if set_by is None else None
        missing = False
        if name == "offline":
            if value:
                os.environ["HF_HUB_OFFLINE"] = "1"
                # So a refusal for want of a download names where it was turned on.
                os.environ[errors.OFFLINE_SET_IN] = "Settings"
        elif name in ("allow_abliteration", "allow_vocab_trim", "allow_mcp"):
            pass  # Read live without requiring a server restart.
        elif value is not None:
            if Path(value).is_dir():
                variable = "HF_HUB_CACHE" if name == "models_folder" else "ACTUATOR_HOME"
                os.environ[variable] = value
            else:
                missing = True
        started[name] = {"set_by": set_by, "missing": missing, "applied": value}
    _started = started


def offline_now() -> bool:
    """Whether this server is offline (Settings > Offline, or ``HF_HUB_OFFLINE`` where it was
    started): nothing it does asks the network for a model's files."""
    try:
        from huggingface_hub import constants
    except ImportError:
        return any(os.environ.get(v, "").upper() in _TRUE for v in VARIABLES["offline"])
    return bool(constants.HF_HUB_OFFLINE)


def abliteration_allowed() -> bool:
    """Whether refusal removal (abliteration) is enabled: ``ACTUATOR_ALLOW_ABLITERATION`` if set
    in the environment, else ``allow_abliteration`` saved in ``settings.json`` (default ``False``).
    Takes effect immediately without a server restart."""
    raw = os.environ.get("ACTUATOR_ALLOW_ABLITERATION")
    if raw:
        return raw.strip().upper() in _TRUE
    return bool(saved().get("allow_abliteration", False))


def vocab_trim_allowed() -> bool:
    """Whether vocabulary trimming (``--trim-vocab``) is enabled: ``ACTUATOR_ALLOW_VOCAB_TRIM`` if
    set in the environment, else ``allow_vocab_trim`` saved in ``settings.json`` (default
    ``False``). Takes effect immediately without a server restart."""
    raw = os.environ.get("ACTUATOR_ALLOW_VOCAB_TRIM")
    if raw:
        return raw.strip().upper() in _TRUE
    return bool(saved().get("allow_vocab_trim", False))


def mcp_allowed() -> bool:
    """Whether local AI agent access (``POST /mcp``) is enabled in settings:
    ``ACTUATOR_ALLOW_MCP`` if set in the environment, else ``allow_mcp`` saved in
    ``settings.json`` (default ``False``). Takes effect immediately without a server restart."""
    raw = os.environ.get("ACTUATOR_ALLOW_MCP")
    if raw:
        return raw.strip().upper() in _TRUE
    return bool(saved().get("allow_mcp", False))


def _models_now() -> str:
    try:
        from huggingface_hub import constants
    except ImportError:  # huggingface_hub's own rule (constants.py), for before it is installed
        home = os.environ.get("HF_HOME") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
            "huggingface",
        )
        found = (
            os.environ.get("HF_HUB_CACHE")
            or os.environ.get("HUGGINGFACE_HUB_CACHE")
            or os.path.join(home, "hub")
        )
        return os.path.expandvars(os.path.expanduser(found))
    return str(constants.HF_HUB_CACHE)


def state(root: Path, *, flags: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Each setting: ``value`` (in effect in this server now), ``saved`` (the person's choice,
    ``null`` for the default), ``set_by`` (the variable, or ``--root``, that decided it where the
    server was started, so the file is not read for it), ``missing`` (the saved folder was not
    there when the server started, so the default is in use) and ``pending`` (the saved choice
    takes effect when the server starts again; always ``false`` for ``allow_abliteration`` and
    ``allow_vocab_trim``, and ``allow_mcp``, which take effect immediately). ``flags`` names a
    switch the server was started with that turns a setting on for as long as it runs
    (``{"allow_mcp": "--mcp"}``): that setting is on, and ``set_by`` is the flag."""
    chosen = saved()
    started = _started or {
        name: {"set_by": _set_by(name), "missing": False, "applied": None} for name in NAMES
    }
    now: dict[str, Any] = {
        "offline": offline_now(),
        "models_folder": _models_now(),
        "runs_folder": str(root),
        "allow_abliteration": abliteration_allowed(),
        "allow_vocab_trim": vocab_trim_allowed(),
        "allow_mcp": mcp_allowed(),
    }
    flagged = dict(flags or {})
    shown: dict[str, Any] = {}
    for name in NAMES:
        mine = chosen.get(name)
        if name in ("allow_abliteration", "allow_vocab_trim", "allow_mcp"):
            flag = flagged.get(name)
            shown[name] = {
                "value": True if flag else now[name],
                "saved": mine,
                "set_by": flag or _set_by(name),
                "missing": False,
                "pending": False,
            }
            continue
        found = started.get(name) or {"set_by": _set_by(name), "missing": False, "applied": None}
        same = (
            bool(mine) == bool(found["applied"])
            if name == "offline"
            else mine in (found["applied"], now[name])
        )
        shown[name] = {
            "value": now[name],
            "saved": mine,
            "set_by": found["set_by"],
            "missing": found["missing"],
            "pending": found["set_by"] is None and not same,
        }
    return shown


def _folder(name: str, raw: Any) -> str:
    """``raw`` as a folder this server can keep ``name``'s files in, refused in plain words."""
    what = "downloaded models" if name == "models_folder" else "projects"
    if not isinstance(raw, str) or not raw.strip():
        raise ActuatorRefusal(f"Give the folder to keep {what} in.")
    folder = Path(raw.strip()).expanduser()
    if not folder.is_absolute():
        raise ActuatorRefusal(f"Give the whole path of the folder, from the top: {raw} is not.")
    if not folder.exists():
        raise ActuatorRefusal(f"There is no folder at {folder}. Choose a folder that exists.")
    if not folder.is_dir():
        raise ActuatorRefusal(f"{folder} is a file, not a folder. Choose a folder.")
    try:
        handle, probe = tempfile.mkstemp(dir=folder, prefix=".actuator-check-")
        os.close(handle)
        os.unlink(probe)
    except OSError:
        raise ActuatorRefusal(
            f"Actuator cannot write in {folder}. Choose a folder you can write to."
        ) from None
    folder = folder.resolve()
    if name == "runs_folder" and not (folder / _LOCK).exists():
        others = [entry.name for entry in folder.iterdir() if entry.name not in _IGNORED]
        if others:
            raise ActuatorRefusal(
                f"{folder} already holds other files, and Actuator keeps only its own projects "
                f"in its folder. Choose an empty folder, or one Actuator has kept projects in "
                f"before."
            )
    return str(folder)


def save(
    changes: dict[str, Any], root: Path, *, flags: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Save ``changes`` (``offline``, ``allow_abliteration``, ``allow_vocab_trim``, ``allow_mcp``:
    true or false; ``models_folder``, ``runs_folder``: a folder's path; ``null`` returns a setting
    to its default) and return :func:`state` (``flags`` as it takes them). A setting a variable or
    a start-up flag decides is refused, and so is a folder that is
    not there, is not a folder, cannot be written in, or (for projects) already holds files that
    are not Actuator's."""
    unknown = sorted(set(changes) - set(NAMES))
    if unknown:
        raise ActuatorRefusal(f"{', '.join(unknown)}: not a setting; the settings are {', '.join(NAMES)}.")
    current = state(root, flags=flags)
    chosen = saved()
    for name, value in changes.items():
        if current[name]["set_by"] is not None:
            raise ActuatorRefusal(
                f"{current[name]['set_by']}, set where Actuator's server was started, decides "
                f"this; change it there."
            )
        if value is None:
            chosen.pop(name, None)
        elif name in ("offline", "allow_abliteration", "allow_vocab_trim", "allow_mcp"):
            if not isinstance(value, bool):
                raise ActuatorRefusal(f"{name} is true or false.")
            chosen[name] = value
        else:
            chosen[name] = _folder(name, value)
    where = path()
    where.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=where.parent, prefix=".settings-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(chosen, indent=2) + "\n")
        os.replace(temporary, where)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return state(root, flags=flags)
