"""``actuator init`` — scaffold a pip-installable pack, discovered through entry points.

``actuator init probe-pack`` writes a pip-installable package with a hatchling
``pyproject.toml``.

What a scaffold has to be, or it is worse than a blank directory: **the thing it
writes must already work.** ``actuator init probe-pack demo && pip install ./demo
&& actuator packs list`` registers ``demo`` — the manifest validates, the entry
point resolves, and the probe pack's committed digest matches its own bytes,
because this module computes the digest from the prompts it just wrote rather than
leaving a ``<FILL ME IN>`` that turns the pack's first load into a refusal.

**Pinned deps.** The generated ``pyproject.toml`` pins Actuator to a range rather
than depending on it openly: a pack is a manifest plus artifacts read by a
validator, and the validator is versioned by ``MANIFEST_SCHEMA``.

Stdlib only — scaffolding a pack must not need a trainer stack.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.packs.manifest import MANIFEST_SCHEMA

__all__ = ["KINDS", "ScaffoldError", "ScaffoldReport", "scaffold"]

KINDS: tuple[str, ...] = ("probe-pack", "controller-preset", "runtime-pack")
"""What ``actuator init`` can make.

``runtime-pack`` is the one executable form for the pack interface's
sensor/law/knob/default recipe bundle; authors do not scaffold four mutually
dependent distributions.
"""

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

# The scaffolding release's minor series (PEP 440 `~=0.1.0`). PyPI's `actuator` is another
# project (0.0.1-0.0.25, 0.2.0 on): a range overlapping those lets pip replace Actuator with it.
ACTUATOR_PIN = "actuator>=0.1.0,<0.2"


class ScaffoldError(ActuatorRefusal, ValueError):
    """``actuator init`` will not write here, and why."""


@dataclass(frozen=True)
class ScaffoldReport:
    """What was written, so the CLI can print it and a test can assert it."""

    kind: str
    name: str
    root: str
    files: tuple[str, ...]
    """Repo-relative paths of every file written, in write order."""

    next_steps: tuple[str, ...]
    """The exact commands that take this directory to a registered pack. Printed
    verbatim; a scaffold whose output an operator has to guess at is a template,
    not a tool."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "root": self.root,
            "files": list(self.files),
            "next_steps": list(self.next_steps),
        }


def scaffold(kind: str, name: str, *, dest: str | Path = ".") -> ScaffoldReport:
    """Write one pack skeleton under ``dest/name``. Refuses to overwrite."""
    if kind not in KINDS:
        raise ScaffoldError(
            f"unknown pack kind {kind!r}. `actuator init` scaffolds {list(KINDS)}. "
            f"Use runtime-pack for a sensor/law/knob/default-recipe bundle."
        )
    if not _NAME_RE.match(name):
        raise ScaffoldError(
            f"pack name {name!r} is not a distribution-shaped name (lowercase, "
            f"starting alphanumeric, then letters/digits/._-). It becomes a "
            f"directory name, a Python package name and a key an operator types "
            f"into a recipe."
        )
    root = Path(dest) / name
    if root.exists() and any(root.iterdir()):
        raise ScaffoldError(
            f"{root} already exists and is not empty. `actuator init` never writes "
            f"into an occupied directory: a scaffold that merges into somebody's "
            f"work is a scaffold that can destroy it."
        )
    module = "actuator_pack_" + re.sub(r"[.-]", "_", name)
    written: list[str] = []
    if kind == "probe-pack":
        written = _probe_pack(root, name, module)
        steps = (
            f"pip install ./{name}",
            "actuator packs list",
            f"# then name it in a recipe:  preserve: [{{probe: {name}, setpoint: no-regression}}]",
        )
    elif kind == "controller-preset":
        written = _controller_preset(root, name, module)
        steps = (
            f"pip install ./{name}",
            "actuator packs list",
            f"# then name it in a recipe:  guardrails: [{name}]",
        )
    else:
        written = _runtime_pack(root, name, module)
        steps = (
            f"pip install ./{name}",
            "actuator packs list",
            f"# then select it in a recipe:  packs: {{loop: {{name: {name}}}}}",
        )
    return ScaffoldReport(
        kind=kind, name=name, root=str(root), files=tuple(written), next_steps=steps
    )


def _write(path: Path, text: str, written: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8 and "\n" pinned for the reason the probe extraction scripts pin them:
    # a pack whose committed digest depends on the locale of the machine that
    # wrote it refuses its own bytes on the next machine.
    path.write_text(text, encoding="utf-8", newline="\n")
    written.append(str(path))


def _pyproject(name: str, module: str, summary: str) -> str:
    return f'''[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "{name}"
version = "0.1.0"
description = "{summary}"
requires-python = ">=3.10"
# Pinned: a pack declares the Actuator range whose manifest schema
# and artifact formats it was written against. The registry checks the schema
# string itself ({MANIFEST_SCHEMA}); this pin is what a resolver checks.
dependencies = ["{ACTUATOR_PIN}"]

# The one line that makes this directory a pack. `actuator packs list` reads this
# group, resolves the value to a manifest MAPPING, and validates it -- the pack's
# implementation modules are never imported to produce a listing.
[project.entry-points."actuator.packs"]
{name} = "{module}:MANIFEST"

[tool.hatch.build.targets.wheel]
# Ships every file under the package directory, not only the .py ones, so the
# artifacts travel with the manifest that declares them.
packages = ["{module}"]
'''


def _probe_pack(root: Path, name: str, module: str) -> list[str]:
    written: list[str] = []
    summary = f"Probe pack {name}: a frozen, seed-pinned prompt set with a deterministic rubric."
    prompts = [
        {"id": f"{name}-001", "text": "What is 2 + 3?\nAnswer:", "answer": "5"},
        {"id": f"{name}-002", "text": "What is 10 - 4?\nAnswer:", "answer": "6"},
    ]
    body = "".join(json.dumps(p, sort_keys=True) + "\n" for p in prompts)
    digest = "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()
    pack = {
        "name": name,
        "version": "0.1.0",
        "seed": 0,
        # One of the six masking conventions (actuator.probes.pack.MASK_POLICIES); a
        # KL sensor reads this to know which positions these prompts are
        # scored over.
        "mask_policy": "shifted_attention",
        "rubric": {"kind": "final_number_exact_match", "params": {}},
        "provenance": {
            "source": "authored-for-actuator",
            "revision": "",
            "method": (
                "AUTHORED BY `actuator init probe-pack`. Replace these prompts with "
                "your own, re-run the digest, and record here how the rows were "
                "selected -- in enough detail that somebody else can repeat it. A "
                "probe set is evidence; this field is the method behind it."
            ),
            "script": f"TODO: repo-relative path of the script that produced {name}/prompts.jsonl",
            "sha256": digest,
            "row_indices": [],
        },
    }
    _write(root / "pyproject.toml", _pyproject(name, module, summary), written)
    _write(
        root / module / "__init__.py",
        f'''"""The {name} probe pack, as an Actuator pack."""

MANIFEST = {{
    "schema": "{MANIFEST_SCHEMA}",
    "name": "{name}",
    "version": "0.1.0",
    "summary": "{summary}",
    "root": "packs",
    "requires_actuator": "{ACTUATOR_PIN.removeprefix("actuator")}",
    "provides": {{"probes": ["{name}"]}},
}}
''',
        written,
    )
    _write(root / module / "packs" / name / "prompts.jsonl", body, written)
    _write(
        root / module / "packs" / name / "pack.json",
        json.dumps(pack, indent=1, sort_keys=True) + "\n",
        written,
    )
    _write(
        root / module / "packs" / name / "PROVENANCE.md",
        f"""# {name} — provenance

The same facts as `pack.json`, for a human opening this directory.

* **source:** authored-for-actuator
* **method:** scaffolded by `actuator init probe-pack {name}`; REPLACE the two
  placeholder prompts and re-derive the digest.
* **digest of `prompts.jsonl`:** `{digest}`

`actuator` recomputes that digest on every load and refuses a mismatch, so a
prompt set that drifts is caught rather than silently making two runs
incomparable.

## Re-deriving the digest after editing prompts.jsonl

```sh
python - <<'PY'
import hashlib, json, pathlib
p = pathlib.Path("{module}/packs/{name}/prompts.jsonl")
d = "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
m = pathlib.Path("{module}/packs/{name}/pack.json")
doc = json.loads(m.read_text())
doc["provenance"]["sha256"] = d
m.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\\n")
print(d)
PY
```
""",
        written,
    )
    _write(
        root / "README.md",
        f"""# {name}

An Actuator probe pack. Install it and it is nameable in a recipe:

```sh
pip install ./{name}
actuator packs list
```

```yaml
preserve:
  - probe: {name}
    setpoint: no-regression
```

## What a probe pack is

A frozen, seed-pinned prompt set plus a **deterministic** rubric. Not a judge:
Actuator rejects LLM-judge rubrics outright, because a sensor that cannot be
qualified cannot be allowed to steer.

## Layout

```
{module}/__init__.py                 the MANIFEST the entry point resolves to
{module}/packs/{name}/pack.json      manifest: rubric, seed, mask policy, provenance
{module}/packs/{name}/prompts.jsonl  the frozen prompts, one JSON object per line
{module}/packs/{name}/PROVENANCE.md  the same facts in prose
```

## Before you publish

1. Replace the placeholder prompts.
2. Re-derive `provenance.sha256` (the snippet is in `PROVENANCE.md`).
3. Fill in `provenance.method` and `.script`. Both are printed on a receipt that
   cites this pack.
""",
        written,
    )
    return written


def _controller_preset(root: Path, name: str, module: str) -> list[str]:
    written: list[str] = []
    summary = f"Controller preset {name}: one guardrail configuration, as a config of the shipped GuardrailNode."
    preset: Mapping[str, Any] = {
        "name": name,
        "notes": (
            "SCAFFOLD. This is nan_halt's shape: a boolean predicate on "
            "stability/non_finite with no patience, latched permanently. Change "
            "`observes` and `predicate` to the signal you mean; a signal the "
            "backend cannot produce is refused at compile, before anything is "
            "measured, naming guardrails[i]."
        ),
        "signals": {
            "stability/non_finite": {
                "mode": "host",
                "reduce": "max",
                "unit": "bool",
                # Never `true` by default: Actuator caps an ACTIVE controller on an
                # unqualified sensor at `guard`, and a preset that asserted its own
                # qualification would launder an ungated correlation into an
                # authorisation.
                "qualified": False,
            }
        },
        "knobs": {},
        "controllers": {
            name: {
                "kind": "guardrail",
                "mode": "guard",
                "observes": "signal:stability/non_finite",
                "predicate": {
                    "kind": "absolute_threshold",
                    "threshold": 0.5,
                    "direction": "above",
                },
                "halt_patience": 1,
                "rollback_patience": None,
                "halt_max_checks": None,
                "auto_resume": False,
                "latch": "permanent",
                # An assembled-but-unarmed guardrail is a refusal. A
                # recipe that declares protection and forgets to arm it runs
                # completely unprotected while looking protected.
                "initial_state": "armed",
                "verbs": ["halt"],
                "subscribe": {"cadence": "1step", "patience": 1},
            }
        },
    }
    _write(root / "pyproject.toml", _pyproject(name, module, summary), written)
    _write(
        root / module / "__init__.py",
        f'''"""The {name} controller preset, as an Actuator pack."""

MANIFEST = {{
    "schema": "{MANIFEST_SCHEMA}",
    "name": "{name}",
    "version": "0.1.0",
    "summary": "{summary}",
    "root": "presets",
    "requires_actuator": "{ACTUATOR_PIN.removeprefix("actuator")}",
    "provides": {{"presets": ["{name}"]}},
}}
''',
        written,
    )
    _write(
        root / module / "presets" / f"{name}.json",
        json.dumps(preset, indent=1, sort_keys=True) + "\n",
        written,
    )
    _write(
        root / "README.md",
        f"""# {name}

An Actuator controller preset: one named configuration of the single
`GuardrailNode` — predicate -> debounce/patience -> action -> latch.

```sh
pip install ./{name}
actuator packs list
```

```yaml
guardrails: [{name}]
```

## What to change

`{module}/presets/{name}.json` ships `nan_halt`'s shape. The two fields that
decide what this preset *is*:

* `observes` — `signal:<wire name>`. The backend has to be able to produce it, or
  the recipe is refused at compile, before anything is measured.
* `predicate` — the breach test, plus `halt_patience` / `latch` / `auto_resume`
  for how much evidence a breach needs and whether recovery is automatic.

`qualified` stays `false`. Actuator caps an active controller reading an
unqualified sensor at `guard`; a preset asserting its own qualification would
launder an ungated correlation into an authorisation.
""",
        written,
    )
    return written


def _runtime_pack(root: Path, name: str, module: str) -> list[str]:
    """One immediately verifiable runtime Pack with replaceable sample components."""
    written: list[str] = []
    summary = f"Runtime pack {name}: one sensor, controller law, knob, and default loop."
    _write(root / "pyproject.toml", _pyproject(name, module, summary), written)
    _write(
        root / module / "__init__.py",
        f'''"""The {name} executable Actuator pack."""

MANIFEST = {{
    "schema": "{MANIFEST_SCHEMA}",
    "name": "{name}",
    "version": "0.1.0",
    "summary": "{summary}",
    "runtime": "{module}.runtime:PACK",
    "requires_actuator": "{ACTUATOR_PIN.removeprefix("actuator")}",
    "provides": {{
        "sensors": ["{name}"],
        "laws": ["{name}"],
        "knobs": ["{name}"],
        "recipes": ["{name}"],
    }},
}}
''',
        written,
    )
    _write(
        root / module / "runtime.py",
        f'''"""Executable values for the {name} pack."""

from actuator.packs.runtime import BoundedKnob, ContextSensor, ControlAction, LoopSpec, Pack


class {''.join(part.title() for part in module.split('_'))}Law:
    """Sample pure law. Replace it while preserving the state-in/state-out boundary."""

    name = "{name}"

    def decide(self, measurement, setpoint, state):
        active = float(measurement.value) >= float(setpoint)
        return (
            ControlAction({{"{name}": 1.0 if active else 0.0}}, audit={{"active": active}}),
            {{"active": active}},
        )


PACK = Pack(
    name="{name}",
    version="0.1.0",
    sensors={{"{name}": ContextSensor("{name}", source="metrics/{name}")}},
    laws={{
        "{name}": {''.join(part.title() for part in module.split('_'))}Law()
    }},
    knobs={{"{name}": BoundedKnob("{name}", minimum=0.0, maximum=1.0, max_delta=0.1)}},
    recipe=LoopSpec(
        sensor="{name}", law="{name}", knobs=("{name}",), cadence="1step"
    ),
)
''',
        written,
    )
    _write(
        root / "README.md",
        f"""# {name}

An executable Actuator runtime pack. It starts with one context
sensor, one threshold law, one bounded knob, and one default loop. Replace those
sample values in `{module}/runtime.py`; `actuator packs list` imports the declared
runtime only during explicit verification or resolution and refuses a
manifest/object mismatch.
""",
        written,
    )
    return written
