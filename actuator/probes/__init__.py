"""``actuator.probes`` — probe packs, and the registry they are found through.

The format (:mod:`actuator.probes.pack`) is frozen; the loader that consumes it is
:mod:`actuator.recipes.schema`.

Packs ship as directories under ``packs/``. **Discovery is the registry** —
:mod:`actuator.packs.discovery`, the ``actuator.packs`` entry-point group, which
is the path a pip-installed third-party pack arrives on. This package declares its
own packs through that group like anybody else (``actuator.probes.manifest``), so
there is no first-party branch to keep in agreement with a third-party one: one
pack interface for first-party and third-party components alike, in the discovery as in
the interface.

``PACK_NAMES``, :func:`pack_dir` and :func:`load_pack` are what consumers use, and
``compile_recipe`` refuses an unknown ``preserve[i].probe`` against
``PACK_NAMES``, so a pack installed from PyPI is nameable there with no change
anywhere.
"""

from __future__ import annotations

from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.packs.discovery import probe_pack_dirs
from actuator.probes.manifest import PACKS_ROOT
from actuator.probes.pack import (
    PackScore,
    Probe,
    ProbePack,
    Provenance,
    Rubric,
    read_pack,
    sha256_of,
)

__all__ = [
    "PACKS_ROOT",
    "PACK_NAMES",
    "PackScore",
    "Probe",
    "ProbePack",
    "Provenance",
    "Rubric",
    "load_pack",
    "load_pack_from",
    "pack_dir",
    "read_pack",
    "sha256_of",
]

_REGISTERED: dict[str, Path] = probe_pack_dirs()
"""Resolved once, at import.

Not a cache with an invalidation story: a one-shot resolution. A pack installed
*during* a running process is not visible — `pip install` and a long-lived process
are not the same session — and pretending otherwise would mean re-walking every
installed distribution on every recipe compile."""

PACK_NAMES: tuple[str, ...] = tuple(_REGISTERED)


class UnknownProbePack(ActuatorRefusal, KeyError):
    """Named a pack that does not ship. ``__str__`` is overridden because
    ``str(KeyError("x"))`` is ``"'x'"`` — the message would render in quotes."""

    def __str__(self) -> str:
        return self.args[0] if self.args else ""


def pack_dir(name: str) -> Path:
    """The directory a registered pack's bytes live in, first- or third-party.

    Read off the registry rather than composed from :data:`PACKS_ROOT`: a pack that
    arrived through ``pip install`` lives inside *its own* distribution, and
    building the path from this package's root would look in the wrong place while
    reporting the right name.
    """
    if name not in _REGISTERED:
        raise UnknownProbePack(
            f"unknown probe pack {name!r}; installed packs are {list(PACK_NAMES)}"
        )
    return _REGISTERED[name]


def load_pack(name: str) -> ProbePack:
    """Load a registered pack by name, verifying its committed bytes."""
    return read_pack(pack_dir(name))


def load_pack_from(directory: str | Path) -> ProbePack:
    """Load a pack from any directory — the seam a pip-installed pack would use."""
    return read_pack(Path(directory))
