"""Pack discovery — the pack registry, walked by one code path.

Everything extendable is a pip-installable pack with pinned dependencies, the
packaging shape that grew an ecosystem in this audience (Environments Hub), which
makes the library of controllable properties a community surface without opening
the kernel.

Discovery is the ``actuator.packs`` **entry-point group**, and the four probe packs
that ship inside this repository are discovered through it like everybody else's.
A ``Path.iterdir()`` over a directory inside the wheel would be a code path only a
first-party pack can ever be on — a privileged tier, in the one place where it
would look like plumbing rather than like a decision.

**Refused means refused, not warned.** A pack whose manifest does not validate
contributes **no capability**: its probe packs are not loadable, its presets are
not resolvable, and ``actuator packs list`` exits non-zero. It is still *listed*,
with its refusal, because a pack an operator installed and cannot use has to be
visible or the failure is a mystery. What it may not do is take effect.

**One misbehaving pack may not break the listing.** An entry point that raises on
load is refused with the exception text attached, never propagated: a third-party
package with a broken ``__init__`` would otherwise make ``actuator packs list``
unable to tell anybody why.

Stdlib only.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.packs.manifest import ManifestError, PackManifest, parse_manifest

__all__ = [
    "ENTRY_POINT_GROUP",
    "FIRST_PARTY_ENTRY",
    "InstalledPack",
    "PackCollision",
    "PresetContentError",
    "installed_packs",
    "preset_files",
    "probe_pack_dirs",
    "read_preset",
    "runtime_packs",
]

ENTRY_POINT_GROUP = "actuator.packs"

FIRST_PARTY_ENTRY = ("actuator-probes", "actuator.probes.manifest:MANIFEST")
"""This repository's own entry point, declared in its ``pyproject.toml``.

Named here as well for one reason, and it is not a second registry: when the
distribution metadata is not visible — an uninstalled source tree, a vendored
copy — :func:`installed_packs` imports **this same object** and hands it to **this
same validator**. What must not exist is two *validation* paths; a source tree
whose probe packs silently vanish is a failure mode a test suite meets before an
operator does.
"""


class PackCollision(ActuatorRefusal, ValueError):
    """Two installed packs claim one capability name."""


@dataclass(frozen=True)
class InstalledPack:
    """One entry point in the group, validated or refused."""

    source: str
    """``<distribution>:<entry point name>``, or ``import:<module>`` for the
    metadata-less fallback. Every refusal cites it, because the operator did not
    write this document and needs to know which installed package did."""

    manifest: PackManifest | None
    base_dir: str
    """Directory of the module the entry point resolves to. Provided artifacts are
    located relative to it, so a pack works the same installed or on a path."""

    refusal: str = ""
    """Empty when the pack is registered. Non-empty means it contributes nothing."""

    problems: tuple[str, ...] = ()
    """Artifact-level failures found by ``verify=True`` — a probe pack whose bytes
    do not match its own digest, a preset that does not parse. Separate from
    :attr:`refusal` because the manifest can be perfectly valid while the files it
    points at are not, and the two are different repairs."""

    @property
    def accepted(self) -> bool:
        return self.refusal == "" and not self.problems

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "manifest": self.manifest.as_dict() if self.manifest else None,
            "base_dir": self.base_dir,
            "accepted": self.accepted,
            "refusal": self.refusal,
            "problems": list(self.problems),
        }


def _entry_points() -> list[tuple[str, str, str]]:
    """``(distribution, entry point name, value)`` for the group, sorted."""
    found: list[tuple[str, str, str]] = []
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        dist = getattr(getattr(ep, "dist", None), "name", "") or "<unknown>"
        found.append((dist, ep.name, ep.value))
    return sorted(found)


def _load_value(value: str) -> tuple[Any, str]:
    """Resolve ``module:attr`` to ``(object, module directory)``.

    Importing the module named by the entry point is unavoidable — that is what an
    entry point is. What is avoided is importing the pack's *implementation*: the
    value points at a manifest mapping, so a listing costs one module import and
    never touches a sensor, a law or a knob.
    """
    module_name, _, attr = value.partition(":")
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in [p for p in attr.split(".") if p]:
        obj = getattr(obj, part)
    base = Path(getattr(module, "__file__", "") or ".").resolve().parent
    return obj, str(base)


def installed_packs(*, verify: bool = False) -> tuple[InstalledPack, ...]:
    """Every pack the environment offers, each accepted or refused.

    Args:
        verify: also read file artifacts each accepted manifest promises — a probe
            pack's ``pack.json``/``prompts.jsonl`` (which re-derives the committed
            digest), a preset's JSON, and executable runtime objects. Runtime objects
            are also verified whenever :func:`runtime_packs` resolves them for use;
            ordinary manifest listing leaves their implementation modules unimported.
            File sweeps are off by default because
            :func:`probe_pack_dirs` runs at import time of
            :mod:`actuator.probes` and a digest sweep of every installed pack is
            not what an import should cost; ``actuator packs list`` turns it on,
            which is where an operator is asking the question.
    """
    records: list[InstalledPack] = []
    entries = _entry_points()
    # The first-party entry is identified by its VALUE (the module:attr it
    # resolves to), never by its entry-point name: a third-party distribution
    # that names its entry point "actuator-probes" is an ordinary pack whose
    # claims collide with the shipped ones, not a switch that turns the shipped
    # packs off. (Matching on the name would do exactly that — the fallback
    # suppressed and the imposter serving gsm8k-mini's bytes.)
    first_party = [e for e in entries if e[2] == FIRST_PARTY_ENTRY[1]]
    others = [e for e in entries if e[2] != FIRST_PARTY_ENTRY[1]]
    if not first_party:
        # Same object, same validator, different way of finding it.
        first_party = [("actuator", FIRST_PARTY_ENTRY[0], FIRST_PARTY_ENTRY[1])]
    # First-party first, then sorted order. This is claim PRIORITY, not a second
    # validation path: the shipped packs are
    # the one set whose provenance this tool itself vouches for, so a
    # pip-installed pack may extend the namespace and may never silently replace
    # a shipped name — it is refused with the collision named, exactly as any
    # two third-party packs colliding with each other are.
    entries = first_party + others
    claimed: dict[tuple[str, str], str] = {}
    for dist, name, value in entries:
        source = f"{dist}:{name}"
        try:
            document, base_dir = _load_value(value)
        except Exception as exc:  # noqa: BLE001 - a third-party import may raise anything
            records.append(
                InstalledPack(
                    source=source,
                    manifest=None,
                    base_dir="",
                    refusal=(
                        f"the entry point {value!r} could not be resolved: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            )
            continue
        try:
            manifest = parse_manifest(document, source=source)
        except Exception as exc:  # noqa: BLE001 - the boundary must contain ANY raise
            # ManifestError is the validator refusing; anything else is the
            # validator CRASHING on hostile input (a non-string `provides` key
            # raises TypeError out of `sorted`, and a mapping is free to lie
            # about every type). Both become this pack's refusal and nothing
            # more: this function runs at `import actuator.probes`, so an
            # exception escaping here takes down every CLI command on the
            # machine — one installed package must never be able to do that.
            detail = (
                str(exc)
                if isinstance(exc, ManifestError)
                else f"the manifest did not validate: {type(exc).__name__}: {exc}"
            )
            records.append(
                InstalledPack(
                    source=source,
                    manifest=None,
                    base_dir=base_dir,
                    refusal=detail,
                )
            )
            continue
        # A pack that cannot deliver its declarations may not reserve their
        # names and make a later healthy pack look like the collision. Verify
        # before mutating the claim table; acceptance/refusal is whole-manifest.
        problems: tuple[str, ...] = ()
        if verify:
            problems = _verify_runtime(manifest) + _verify(manifest, Path(base_dir))
        if problems:
            records.append(
                InstalledPack(
                    source=source,
                    manifest=manifest,
                    base_dir=base_dir,
                    problems=problems,
                )
            )
            continue
        collision = _claim(manifest, source, claimed)
        if collision:
            records.append(
                InstalledPack(
                    source=source,
                    manifest=manifest,
                    base_dir=base_dir,
                    refusal=collision,
                )
            )
            continue
        records.append(
            InstalledPack(
                source=source,
                manifest=manifest,
                base_dir=base_dir,
                problems=problems,
            )
        )
    return tuple(records)


def _claim(
    manifest: PackManifest, source: str, claimed: dict[tuple[str, str], str]
) -> str:
    """Register this pack's names, or return the refusal for a collision.

    First claim wins and the order is first-party-then-sorted (see
    :func:`installed_packs`), so which pack loses is a property of the
    environment rather than of import timing — a
    registry whose winner depends on when something was imported is a registry
    that cannot be reasoned about.
    """
    for kind in manifest.kinds:
        for artifact in manifest.names(kind):
            key = (kind, artifact)
            if key in claimed:
                return (
                    f"declares {kind}.{artifact!r}, which {claimed[key]} already "
                    f"provides. Two installed packs claiming one capability name is "
                    f"an ambiguity nothing downstream can resolve — a recipe naming "
                    f"it would get whichever the loader happened to see first — so "
                    f"this pack is refused rather than silently shadowed, and NONE "
                    f"of its other declarations are registered either (a manifest "
                    f"is accepted or refused whole). Uninstall one of the two."
                )
    for kind in manifest.kinds:
        for artifact in manifest.names(kind):
            claimed[(kind, artifact)] = source
    return ""


def _verify(manifest: PackManifest, base_dir: Path) -> tuple[str, ...]:
    """Read what the manifest promises. Returns problems; raises nothing."""
    problems: list[str] = []
    root = (base_dir / manifest.root).resolve()
    for name in manifest.names("probes"):
        directory = root / name
        try:
            # Lazily imported: `actuator.probes` derives its own pack list from
            # this module, so importing it at module scope would be a cycle.
            from actuator.probes.pack import read_pack

            read_pack(directory)
        except Exception as exc:  # noqa: BLE001 - report, never propagate
            problems.append(f"probes.{name}: {type(exc).__name__}: {exc}")
    for name in manifest.names("presets"):
        path = root / f"{name}.json"
        try:
            read_preset(path, name)
        except Exception as exc:  # noqa: BLE001 - report, never propagate
            problems.append(f"presets.{name}: {type(exc).__name__}: {exc}")
    return tuple(problems)


def _verify_runtime(manifest: PackManifest) -> tuple[str, ...]:
    if not manifest.runtime:
        return ()
    try:
        _load_runtime_packs(manifest)
    except Exception as exc:  # noqa: BLE001 - report, never propagate
        return (f"runtime: {type(exc).__name__}: {exc}",)
    return ()


def _load_runtime_packs(manifest: PackManifest) -> dict[str, Any]:
    """Load and structurally verify one manifest's Pack object(s)."""
    from collections.abc import Mapping as ABCMapping
    from collections.abc import Sequence as ABCSequence

    from actuator.packs.runtime import Pack

    value, _ = _load_value(manifest.runtime)
    if isinstance(value, Pack):
        packs = {value.name: value}
    elif isinstance(value, ABCMapping):
        packs = dict(value)
    elif isinstance(value, ABCSequence) and not isinstance(value, (str, bytes)):
        packs = {pack.name: pack for pack in value}
    else:
        raise TypeError(
            f"runtime {manifest.runtime!r} resolved to {type(value).__name__}; "
            "expected Pack, mapping[str, Pack], or sequence[Pack]"
        )
    if not packs:
        raise ValueError(f"runtime {manifest.runtime!r} provides no Packs")
    for name, pack in packs.items():
        if not isinstance(pack, Pack):
            raise TypeError(f"runtime entry {name!r} is {type(pack).__name__}, not Pack")
        if name != pack.name:
            raise ValueError(f"runtime key {name!r} names Pack {pack.name!r}")
        problems = pack.verify()
        if problems:
            raise ValueError(f"runtime Pack {name!r} failed verification: {problems}")

    actual = {
        "sensors": {name for pack in packs.values() for name in pack.sensors},
        "laws": {name for pack in packs.values() for name in pack.laws},
        "knobs": {name for pack in packs.values() for name in pack.knobs},
        "recipes": set(packs),
    }
    for kind, names in actual.items():
        declared = set(manifest.names(kind))
        if names != declared:
            missing = sorted(declared - names)
            undeclared = sorted(names - declared)
            raise ValueError(
                f"runtime {manifest.runtime!r} disagrees with provides.{kind}: "
                f"missing objects={missing}, undeclared objects={undeclared}"
            )
    return dict(sorted(packs.items()))


def runtime_packs(*, verify: bool = True) -> dict[str, Any]:
    """Runtime Pack name -> Pack for every accepted installed distribution."""
    out: dict[str, Any] = {}
    for installed in installed_packs(verify=verify):
        if not installed.accepted or installed.manifest is None or not installed.manifest.runtime:
            continue
        out.update(_load_runtime_packs(installed.manifest))
    return dict(sorted(out.items()))


class PresetContentError(ActuatorRefusal, ValueError):
    """A registered pack's preset FILE does not parse into a Preset.

    Distinct from a name nobody provides (a ``KeyError`` from ``preset()``) —
    conflating the two would mislabel a malformed file as *"no installed pack
    provides it"*, a false diagnosis about a pack that does. And distinct from a
    crash: a broken file in an installed third-party pack must refuse naming the
    pack, never exit as a defect in Actuator."""


def read_preset(path: Path, name: str) -> Any:
    """Load one preset file into the shipped :class:`Preset`, or refuse.

    Public: `recipes.presets.preset()` resolves registry presets through this —
    the SAME reader verification uses, so "verifies" and "resolves" cannot
    diverge. Every content failure — unparseable JSON, a non-object, missing
    keys, a name mismatch — is a :class:`PresetContentError` naming the file:
    the same per-pack containment `installed_packs` applies at the manifest
    boundary, applied at the content boundary this reader is."""
    import json

    from actuator.recipes.presets import Preset

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PresetContentError(
            f"preset {name!r}: {path} does not parse as JSON ({exc}). The pack "
            f"that provides it is installed and its manifest is valid; the preset "
            f"FILE is what is broken."
        ) from None
    if not isinstance(document, dict):
        raise PresetContentError(
            f"preset {name!r}: {path} is JSON but not an object; a preset is a "
            f"mapping with 'name' and 'controllers'."
        )
    if document.get("name") != name:
        raise PresetContentError(
            f"{path.name} declares name {document.get('name')!r}, but the manifest "
            f"provides it as {name!r}; the file name, the manifest and the preset "
            f"have to agree or a recipe naming one gets another"
        )
    missing = [k for k in ("name", "controllers") if k not in document]
    if missing:
        raise PresetContentError(
            f"preset {name!r}: {path.name} is missing {missing}. A preset with no "
            f"controllers configures nothing."
        )
    try:
        return Preset(
            name=str(document["name"]),
            controllers=dict(document["controllers"]),
            signals=dict(document.get("signals", {})),
            knobs=dict(document.get("knobs", {})),
            notes=str(document.get("notes", "")),
        )
    except (TypeError, ValueError) as exc:
        raise PresetContentError(
            f"preset {name!r}: {path.name} does not construct a Preset: {exc}"
        ) from None


def probe_pack_dirs(*, verify: bool = False) -> dict[str, Path]:
    """``probe pack name -> directory``, from every accepted pack.

    This is what ``actuator.probes.PACK_NAMES`` is derived from, which is what
    ``compile_recipe`` refuses an unknown ``preserve[i].probe`` against — so a
    pip-installed probe pack is nameable in a recipe with no change anywhere.
    """
    out: dict[str, Path] = {}
    for pack in installed_packs(verify=verify):
        if not pack.accepted or pack.manifest is None:
            continue
        root = (Path(pack.base_dir) / pack.manifest.root).resolve()
        for name in pack.manifest.names("probes"):
            out[name] = root / name
    return dict(sorted(out.items()))


def preset_files(*, verify: bool = False) -> dict[str, Path]:
    """``preset name -> JSON file``, from every accepted pack."""
    out: dict[str, Path] = {}
    for pack in installed_packs(verify=verify):
        if not pack.accepted or pack.manifest is None:
            continue
        root = (Path(pack.base_dir) / pack.manifest.root).resolve()
        for name in pack.manifest.names("presets"):
            out[name] = root / f"{name}.json"
    return dict(sorted(out.items()))
