"""``actuator agent-docs``: a compact, deterministic reference for coding agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, get_args

import actuator
from actuator.cli import flags
from actuator.cli.commands import EXIT_CRASH, EXIT_INDETERMINATE, EXIT_OK, EXIT_REFUSED, parser
from actuator.cli.declare import as_json, flags_of
from actuator.errors import install_command
from actuator.eval.providers import CLI_PROVIDERS
from actuator.probes.envs import BUILTIN_ENV_NAMES
from actuator.recipes import named
from actuator.recipes.schema import flags as recipe_flags
from actuator.recipes.schema.fields import SavedAs

AgentDocsFlags = {
    "as_json": as_json("emit a compact machine-readable JSON reference instead of Markdown")
}


def agent_docs_data() -> dict[str, Any]:
    """Machine-readable reference derived from the live command and preset tables."""

    def choices(key: str) -> list[str]:
        return [v for one in recipe_flags.kinds(key) for v in one.get("enum", ())]

    return {
        "schema": "actuator.agent-docs/v1",
        "primary_commands": list(parser.PRIMARY_COMMANDS),
        "more_commands": list(parser.MORE_COMMANDS),
        "exit_codes": {
            str(EXIT_OK): "success",
            str(EXIT_REFUSED): "refused_or_blocked",
            str(EXIT_CRASH): "internal_error",
            str(EXIT_INDETERMINATE): "indeterminate",
        },
        "eval_modes": [*flags.EVAL_MODES, "judge:<model>"],
        "export_modes": list(get_args(SavedAs)),
        "engines": choices("training.engine"),
        "presets": list(flags.PRESETS),
        "vllm_weight_sharing_modes": choices("training.vllm_weight_sharing"),
        "custom_optimizers": ["actgra"],
        "control_flags": [f"--{name.replace('_', '-')}" for name in flags_of(flags.ControlFlags)],
        "data_commands": list(parser.subcommands_of("data").choices),
        "providers": {
            "local": ["ollama/<model>", "vllm/<model>", "local:<model>"],
            "cli": [cli["spec_prefix"] for cli in CLI_PROVIDERS],
            "api": ["openai/<model>", "anthropic/<model>", "openrouter/<model>"],
        },
        "rl_environments": {
            "builtin": [f"env:{name}" for name in BUILTIN_ENV_NAMES],
            "external_prefixes": ["vf:", "harbor:", "openenv:"],
            "rewards": [
                "env:<name>",
                "trl:accuracy_reward",
                "format-invariants",
                "judge:<model>",
                "FILE.py:FUNCTION",
            ],
        },
        "sdk": [f"actuator.{name}" for name in actuator.__all__ if name != "__version__"],
    }


def _listed(commands: argparse._SubParsersAction) -> list[str]:
    lines = []
    for about in commands._choices_actions:
        command = commands.choices[about.dest]
        usage = " ".join(command.format_usage().split()).removeprefix("usage: ")
        lines.append(f"- `{usage.replace('[-h] ', '')}` — {str(about.help).rstrip('.')}.")
        if command._subparsers is not None:
            lines += [f"  {line}" for line in _listed(command._subparsers._group_actions[0])]
    return lines


def _commands() -> str:
    lines = ["## Commands", "", *_listed(parser.subcommands_of())]
    lines += ["", "`actuator COMMAND --help` explains every flag.", "", "## Key `train` Flags", ""]
    lines += [f"- `--{name}`: {named.about(name).rstrip('.')}." for name in flags.PRESETS]
    for dest, one in flags_of(flags.TrainEvalFlag, flags.EvalFlags, flags.ControlFlags).items():
        names = one.names or (f"--{dest.replace('_', '-')}",)
        lines.append(f"- `{names[0]}`: {one.options['help'].replace('%%', '%').rstrip('.')}.")
    return "\n".join(lines)


def render_agent_docs() -> str:
    text = Path(__file__).with_name("agent_docs.md").read_text(encoding="utf-8")
    text = text.replace("@commands@", _commands())
    for extra in ("harbor", "openenv"):
        text = text.replace(f"@{extra}@", install_command(extra))
    return text


def run(args: argparse.Namespace) -> int:
    if args.as_json:
        print(json.dumps(agent_docs_data(), indent=2, sort_keys=True))
    else:
        print(render_agent_docs(), end="")
    return 0
