"""Refusal removal through heretic, run headlessly in its own isolated environment."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from actuator.errors import ActuatorRefusal, installer_command

__all__ = ["INSTALL_SPEC", "abliterate", "program", "settings"]

INSTALL_SPEC = (
    "heretic-llm @ "
    "https://github.com/p-e-w/heretic/archive/0146b2760f42cf2c70d6c213b4aa5c916c5cb911.zip"
)


def program() -> Path:
    from actuator.engine import program as in_env

    return in_env(Path(sys.prefix) / "heretic", "heretic")


def settings(model: str, saved: Path) -> dict[str, str | int]:
    from actuator.recipes.schema import hub_source

    name, rev = hub_source(model)
    local = Path(name).expanduser()
    return {
        "model": str(local.resolve()) if rev is None and local.exists() else name,
        **({"model_commit": rev} if rev is not None else {}),
        "export_strategy": "merge",
        "checkpoint_action": "restart",
        "trial_index": 0,
        "model_action": "save",
        "save_directory": str(saved.resolve()),
    }


def abliterate(model: str, out: Path) -> Path:
    heretic = program()
    if not heretic.is_file():
        cmd = installer_command("--with-heretic")
        raise ActuatorRefusal(
            f"abliterate --engine heretic needs heretic ({heretic} missing). Install via {cmd}.",
            code="addon_missing",
            facts={"addon": "heretic", "tool": "heretic", "path": str(heretic)},
            remedies=({"addon": "heretic"}, {"command": cmd}),
        )
    work = out / "heretic"
    saved = out / "model"
    work.mkdir(parents=True)
    cfg = work / "config.toml"
    cfg.write_text(
        "".join(f"{k} = {json.dumps(v)}\n" for k, v in settings(model, saved).items()), "utf-8"
    )
    print(f"  removing refusals with heretic (settings: {cfg})", flush=True)
    res = subprocess.run([str(heretic)], cwd=work, stdin=subprocess.DEVNULL, check=False)
    if not (saved / "config.json").is_file():
        raise ActuatorRefusal(f"heretic exited {res.returncode} without saving a model ({cfg}).")
    return saved
