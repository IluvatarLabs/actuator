"""The pack manifest — the pack interface, as a document a stranger can write.

Every extension — sensor family, controller law, actuation channel — enters
through one interface, so third-party and first-party components are
indistinguishable to the runtime. Everything extendable is a pip-installable pack
with pinned deps, discovered through entry points.

A pack is a normal Python distribution that declares one entry point in the group
``actuator.packs`` pointing at a manifest mapping. This module is the *validator*
for that mapping, and it is the only one: there is no privileged tier for
first-party components, so the shipped probe packs and executable packs are
validated by this function, through this vocabulary, with the same refusals a
third-party pack gets (:mod:`actuator.packs.discovery`).

**Strict, in the recipe loader's sense.** An unknown key is refused rather than
ignored, because a key that is quietly dropped is a capability its author believes
is declared.

Executable kinds name a ``runtime`` object. Discovery imports that object only
when verification was requested, then checks every sensor/controller/knob against
the uniform runtime protocols and every recipe against its Pack wiring. Sensor
*qualification* remains a run-time gate: structural registration says a sensor is
loadable, never that its measurement is qualified to authorize an active loop.

**Stdlib only.** A manifest must be readable on a machine with no trainer stack,
for the same reason a receipt must be.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.packs.claims import first_claim_in

__all__ = [
    "KIND_VOCABULARY",
    "MANIFEST_SCHEMA",
    "REQUIRED_KEYS",
    "VERIFIABLE_KINDS",
    "ManifestError",
    "PackManifest",
    "parse_manifest",
]


class ManifestError(ActuatorRefusal, ValueError):
    """A pack manifest this runtime will not register, and why."""


MANIFEST_SCHEMA = "actuator.pack/v1"

KIND_VOCABULARY: tuple[str, ...] = (
    "probes",
    "presets",
    "sensors",
    "laws",
    "knobs",
    "recipes",
)
"""Every capability kind a pack may declare, as a closed set.

``sensors``/``laws``/``knobs`` are the pack interface's three protocols;
``probes``/``presets``/``recipes`` are its packaging units. Closed on purpose: a
kind outside this list is a capability the runtime has no vocabulary for, so
nothing could ever consume it and the declaration would be decoration on a listing.
"""

VERIFIABLE_KINDS: tuple[str, ...] = KIND_VOCABULARY
"""Every declared kind has a structural or content verifier."""

RUNTIME_KINDS: tuple[str, ...] = ("sensors", "laws", "knobs", "recipes")

REQUIRED_KEYS: tuple[str, ...] = ("schema", "name", "version", "summary", "provides")
_OPTIONAL_KEYS: tuple[str, ...] = ("root", "runtime", "requires_actuator", "homepage")

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclass(frozen=True)
class PackManifest:
    """One validated pack manifest."""

    schema: str
    name: str
    version: str
    summary: str
    """One line, shown by ``actuator packs list``. Scanned for capability claims:
    it is text this project puts on an operator's terminal."""

    provides: Mapping[str, tuple[str, ...]]
    """Capability kind -> the names this pack supplies, sorted."""

    root: str = "."
    """Directory holding the provided artifacts, relative to the module the entry
    point resolves to. ``probes`` are subdirectories of it; ``presets`` are
    ``<name>.json`` files in it."""

    runtime: str = ""
    """Optional ``module:attribute`` resolving to one Pack or Pack collection."""

    requires_actuator: str = ""
    """The Actuator version range this pack was built against, verbatim from the
    manifest. **Recorded and rendered, never resolved** — enforcing it would mean
    a resolver, and pip already owns that; what this buys is an operator being
    able to see the mismatch that explains a refusal."""

    homepage: str = ""

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self.provides))

    def names(self, kind: str) -> tuple[str, ...]:
        return tuple(self.provides.get(kind, ()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "summary": self.summary,
            "provides": {k: list(v) for k, v in sorted(self.provides.items())},
            "root": self.root,
            "runtime": self.runtime,
            "requires_actuator": self.requires_actuator,
            "homepage": self.homepage,
        }


def parse_manifest(document: Any, *, source: str) -> PackManifest:
    """Validate one manifest mapping, or refuse it naming ``source``.

    ``source`` is the entry-point identity (``dist:name``), because a refusal an
    operator cannot trace back to an installed distribution is a refusal they
    cannot act on — they did not write this document, so the message has to say
    which package did.
    """
    if not isinstance(document, Mapping):
        raise ManifestError(
            f"{source}: the entry point resolved to a {type(document).__name__}, not "
            f"a mapping. An 'actuator.packs' entry point names the pack MANIFEST — a "
            f"plain dict — so a listing can be produced without importing the pack's "
            f"implementation modules."
        )
    payload = dict(document)

    unknown = sorted(set(payload) - set(REQUIRED_KEYS) - set(_OPTIONAL_KEYS))
    if unknown:
        raise ManifestError(
            f"{source}: unknown manifest key(s) {unknown}. Manifests are validated "
            f"strictly at every depth: a key that is quietly ignored is a capability "
            f"its author believes is declared. Known keys: "
            f"{sorted((*REQUIRED_KEYS, *_OPTIONAL_KEYS))}."
        )
    missing = [k for k in REQUIRED_KEYS if k not in payload]
    if missing:
        raise ManifestError(f"{source}: manifest is missing required key(s) {missing}.")

    schema = str(payload["schema"])
    if schema != MANIFEST_SCHEMA:
        raise ManifestError(
            f"{source}: manifest declares schema {schema!r}; this build registers "
            f"{MANIFEST_SCHEMA!r}. Registering it anyway would read one version's "
            f"fields under another version's meanings."
        )

    name = str(payload["name"])
    if not _NAME_RE.match(name):
        raise ManifestError(
            f"{source}: pack name {name!r} is not a distribution-shaped name "
            f"(lowercase, starting alphanumeric, then letters/digits/._-). The name "
            f"is what an operator types and what a refusal cites."
        )
    version = str(payload["version"])
    if not version.strip():
        raise ManifestError(f"{source}: manifest declares an empty version.")

    summary = str(payload["summary"]).strip()
    if not summary:
        raise ManifestError(
            f"{source}: manifest declares an empty summary. `actuator packs list` "
            f"prints it; a pack with no description is a row an operator cannot act on."
        )

    claim = first_claim_in([("name", name), ("summary", summary)])
    if claim is not None:
        field, pattern, excerpt = claim
        raise ManifestError(
            f"{source}: manifest field {field!r} makes a capability or benchmark "
            f"claim (matches {pattern!r}): ...{excerpt}... `actuator packs list` "
            f"prints this text on an operator's terminal, and this project does not "
            f"put comparative claims on a user-facing surface — its own manifest is "
            f"held to the same patterns. Describe what the pack CONTAINS; a result "
            f"belongs in a receipt, which carries the evidence behind it."
        )

    provides = _parse_provides(payload["provides"], source=source)
    runtime = str(payload.get("runtime", "")).strip()
    if any(provides.get(kind) for kind in RUNTIME_KINDS):
        module, separator, attribute = runtime.partition(":")
        if not separator or not module or not attribute:
            raise ManifestError(
                f"{source}: executable capabilities {sorted(set(provides) & set(RUNTIME_KINDS))} "
                "need runtime='module:attribute'. Discovery verifies that object against "
                "the Pack protocols; accepting names with no loadable object "
                "would advertise decoration as a capability."
            )

    return PackManifest(
        schema=schema,
        name=name,
        version=version,
        summary=summary,
        provides=provides,
        root=str(payload.get("root", ".")),
        runtime=runtime,
        requires_actuator=str(payload.get("requires_actuator", "")),
        homepage=str(payload.get("homepage", "")),
    )


def _parse_provides(raw: Any, *, source: str) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, Mapping):
        raise ManifestError(
            f"{source}: 'provides' is a {type(raw).__name__}, not a mapping of "
            f"capability kind -> names. Kinds: {list(KIND_VOCABULARY)}."
        )
    if not raw:
        raise ManifestError(
            f"{source}: 'provides' is empty, so this pack supplies nothing. A pack "
            f"that provides nothing is a row in a listing and a dependency in a "
            f"resolver, with no capability behind either."
        )
    out: dict[str, tuple[str, ...]] = {}
    # Sorted by str() of the key: a hostile mapping may mix key types, and a bare
    # sorted() would raise TypeError out of the VALIDATOR — the boundary in
    # discovery.py contains that too, but a validator's job is to refuse, not to
    # crash on the very shape it exists to check.
    for kind, names in sorted(raw.items(), key=lambda kv: str(kv[0])):
        kind = str(kind)
        if kind not in KIND_VOCABULARY:
            raise ManifestError(
                f"{source}: 'provides.{kind}' is not a capability kind this runtime "
                f"has a vocabulary for. Declared kinds are {list(KIND_VOCABULARY)}; "
                f"anything else could never be consumed, so the declaration would be "
                f"decoration on a listing."
            )
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise ManifestError(
                f"{source}: 'provides.{kind}' must be a list of names, got "
                f"{type(names).__name__}."
            )
        cleaned = [str(n) for n in names]
        if not cleaned:
            raise ManifestError(
                f"{source}: 'provides.{kind}' is an empty list. Declare the kind with "
                f"its names, or leave the kind out."
            )
        bad = sorted(n for n in cleaned if not _NAME_RE.match(n))
        if bad:
            raise ManifestError(
                f"{source}: 'provides.{kind}' names {bad}, which are not "
                f"artifact-shaped names (lowercase, starting alphanumeric, then "
                f"letters/digits/._-). A probe pack's name is a directory name and a "
                f"recipe key; a name that cannot be either is unusable."
            )
        duplicates = sorted({n for n in cleaned if cleaned.count(n) > 1})
        if duplicates:
            raise ManifestError(
                f"{source}: 'provides.{kind}' declares {duplicates} more than once. "
                f"Two declarations of one capability is the ambiguity a registry "
                f"exists to remove."
            )
        out[kind] = tuple(sorted(cleaned))
    return out
