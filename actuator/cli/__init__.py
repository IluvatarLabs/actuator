"""``actuator`` — the appliance front door.

    actuator train DATA [--model M] [--out DIR]   write a recipe from your data, then run it
    actuator run <recipe.yaml>       reference -> calibrate -> steer -> guard -> receipt
    actuator validate <recipe.yaml>  dry preflight: bindings, caps, refusals, no plant
    actuator explain <run-dir>       render an existing receipt, deterministically
    actuator explain <run-dir> --json  the receipt, explained, as JSON
    actuator init probe-pack <name>  scaffold a pip-installable pack
    actuator packs list              installed packs, validated, refusals shown

**Quiet by default; ``--verbose`` prints every detail.** A control system that
narrates every step teaches an operator to stop reading it.

**Errors are validation errors, never tracebacks.** Every refusal this tool can
anticipate — a malformed document, a knob nothing can bind, a capability the host
does not offer — is caught and printed as one line naming the recipe key that
caused it. A genuine bug in Actuator still raises: swallowing that would make a
defect indistinguishable from a refusal, which is the failure class this repo is
about.

**No LLM anywhere in ``explain``.** It is deterministic rendering, so the same
receipt produces the same text forever and a diff between two runs is a diff
between two runs.
"""

from actuator.cli._main import build_parser, main

__all__ = ["build_parser", "main"]
