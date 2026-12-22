"""Refusal removal through heretic, a separate program in its own environment.

heretic is never imported, and nothing is copied from it, its refusal markers and prompts
included. The installer puts it in its own environment beside Actuator (``--with-heretic``,
pinned to commit ``0146b276`` or later, the first with headless operation), at
``<install dir>/heretic/``, found the way ``actuator export`` finds llama.cpp: under this
interpreter's prefix (``cli/artifact.py``). The door talks to it through a config file, the
command and the model folder it saves, as heretic's own end-to-end tests drive it: ``heretic``
run in a directory holding ``config.toml`` (``tests/run_tests.py:39-50``,
``tests/qwen3.5-moe/config.toml:13-17``, at ``0146b276``).

heretic reads ``config.toml`` from the directory it runs in (its settings sources,
``src/heretic/config.py:573-594``). Every question heretic asks goes through ``ask_if_unset``,
which asks only when its setting is unset (``utils.py:95-100``), and the door sets each one on
the path to a saved model (:func:`settings`). heretic runs with no input, so a question left
unset is refused rather than answered: prompt_toolkit ends a prompt whose input is closed with
``EOFError`` (``application/application.py:697-699``, read in 3.0.43). heretic catches an
action's error and only prints it (``main.py:963-965``, ``:1418-1422``), and a settings error
also exits 0 (``:216-232``), so the outcome is the saved folder, never the exit code.

Its own settings stay its defaults: the prompt sets, the trial count, the measures. A power user
sets any of them through heretic's own ``HERETIC_<NAME>`` environment variables, which take
precedence over the file (``config.py:590-593``) and reach heretic unchanged.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from actuator.errors import ActuatorRefusal, installer_command

__all__ = ["INSTALL_SPEC", "abliterate", "program", "settings"]

INSTALL_SPEC = (
    "heretic-llm @ https://github.com/p-e-w/heretic/archive/"
    "0146b2760f42cf2c70d6c213b4aa5c916c5cb911.zip"
)
"""Pinned headless-capable heretic commit installed into its own isolated environment."""


def program() -> Path:
    """heretic's command in its installer-made environment: the console script heretic declares
    (``pyproject.toml:70``, ``heretic = "heretic.main:main"``) among that environment's programs."""
    from actuator.engine import program as in_environment

    return in_environment(Path(sys.prefix) / "heretic", "heretic")


def settings(model: str, saved: Path) -> dict[str, str | int]:
    """heretic's settings for one headless run of ``model`` into ``saved``: the model (a local
    directory as its absolute path, since heretic runs in another directory; a Hub id with the
    revision ``owner/repo@revision`` pins as ``model_commit``), and the five settings that
    answer every question on the path to a saved model (``config.py:437-466``), as heretic's
    end-to-end tests set them:

    - ``export_strategy = "merge"``: the abliteration merged into full weights, which the judge,
      chat and export load (``main.py:154-156``, ``:985-1000``);
    - ``checkpoint_action = "restart"``: a study already in the directory is started afresh
      (``main.py:386-391``);
    - ``trial_index = 0``: the first of the best trials, sorted by refusals and then KL
      divergence, so the fewest refusals (``main.py:752-765``, ``:835-839``);
    - ``model_action = "save"`` and ``save_directory``: save it, once (``main.py:920-927``,
      ``:969-1003``)."""
    from actuator.recipes.schema import hub_source

    name, revision = hub_source(model)
    local = Path(name).expanduser()
    found: dict[str, str | int] = (
        {"model": str(local.resolve())} if revision is None and local.exists() else {"model": name}
    )
    if revision is not None:
        found["model_commit"] = revision
    return {
        **found,
        "export_strategy": "merge",
        "checkpoint_action": "restart",
        "trial_index": 0,
        "model_action": "save",
        "save_directory": str(saved.resolve()),
    }


def abliterate(model: str, out: Path) -> Path:
    """Run heretic on ``model`` in ``out/heretic`` (its ``config.toml`` and its study), and
    return ``out/model``, the model it saved."""
    heretic = program()
    if not heretic.is_file():
        raise ActuatorRefusal(
            f"actuator abliterate runs heretic, which is not installed beside this Actuator "
            f"(looked for {heretic}). Install Refusal Removal from the app, or make an "
            f"Actuator environment that has it with Actuator's installer "
            f"({installer_command('--with-heretic')}) and run the actuator in "
            f"actuator/actuator-env/bin. Nothing was run.",
            code="addon_missing",
            facts={"addon": "heretic", "tool": "heretic", "path": str(heretic)},
            remedies=(
                {"addon": "heretic"},
                {"command": installer_command("--with-heretic")},
            ),
        )
    work = out / "heretic"
    saved = out / "model"
    work.mkdir(parents=True)
    config = work / "config.toml"
    # One `key = value` line each: a JSON string or integer is a TOML basic string or integer.
    config.write_text(
        "".join(f"{key} = {json.dumps(value)}\n" for key, value in settings(model, saved).items()),
        encoding="utf-8",
    )
    print(f"  removing refusals with heretic (settings: {config}); its output follows", flush=True)
    finished = subprocess.run([str(heretic)], cwd=work, stdin=subprocess.DEVNULL, check=False)
    if not (saved / "config.json").is_file():
        raise ActuatorRefusal(
            f"heretic stopped without saving a model (it exited {finished.returncode}; its "
            f"output is above). It runs with no input, so a question it asks is refused rather "
            f"than answered. Its settings are in {config}; fix what its output names, and run "
            f"again into a new --out."
        )
    return saved
