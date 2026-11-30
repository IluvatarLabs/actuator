"""``actuator.packs`` — the pack registry and the pack interface.

**Why this is a package rather than a module inside ``probes/``.** A probe pack is
*one kind* of pack. Putting the manifest machinery inside ``actuator/probes`` would
make a controller-preset pack — which has nothing to do with probes — import the
probe package to be validated, and would leave the shared vocabulary owned by one
of its consumers. The registry sits beside the things it registers.

Modules, one direction of dependency:

``claims``     the capability-claim patterns, as a rule about text
``manifest``   the pack manifest and its refusals (the pack interface)
``discovery``  the ``actuator.packs`` entry-point group (the registry)
``scaffold``   ``actuator init``, which writes a pip-installable pack
``runtime``    the executable Sensor/Controller/ActuatorKnob/Pack boundary
``laws``       the five shipped pure controller laws
``builtin``    the four shipped Pack values

**Stdlib only**, and deliberately: validating a manifest and listing what is
installed must work on a machine with no trainer stack, which is the same property
that makes ``actuator validate`` and ``actuator explain`` useful there.
"""

from actuator.packs.claims import FORBIDDEN_CLAIMS, claims_in, first_claim_in
from actuator.packs.discovery import (
    ENTRY_POINT_GROUP,
    InstalledPack,
    installed_packs,
    preset_files,
    probe_pack_dirs,
    runtime_packs,
)
from actuator.packs.laws import (
    DEFAULT_LAW,
    FilteredDerivativeStage,
    IFCPILaw,
    NUPILaw,
    RebalanceLaw,
    StookePIDLaw,
    ThresholdLaw,
    resolve_law,
)
from actuator.packs.manifest import (
    KIND_VOCABULARY,
    MANIFEST_SCHEMA,
    VERIFIABLE_KINDS,
    ManifestError,
    PackManifest,
    parse_manifest,
)
from actuator.packs.runtime import (
    ActuatorKnob,
    BoundedKnob,
    ContextSensor,
    ControlAction,
    Controller,
    LoopSpec,
    LowerableController,
    LowerableSensor,
    Measurement,
    Pack,
    Sensor,
    VectorKnob,
)
from actuator.packs.scaffold import KINDS, ScaffoldError, ScaffoldReport, scaffold

__all__ = [
    "DEFAULT_LAW",
    "ENTRY_POINT_GROUP",
    "FORBIDDEN_CLAIMS",
    "KINDS",
    "KIND_VOCABULARY",
    "MANIFEST_SCHEMA",
    "VERIFIABLE_KINDS",
    "ActuatorKnob",
    "BoundedKnob",
    "ContextSensor",
    "ControlAction",
    "Controller",
    "FilteredDerivativeStage",
    "IFCPILaw",
    "InstalledPack",
    "LoopSpec",
    "LowerableController",
    "LowerableSensor",
    "ManifestError",
    "Measurement",
    "NUPILaw",
    "Pack",
    "PackManifest",
    "RebalanceLaw",
    "ScaffoldError",
    "ScaffoldReport",
    "Sensor",
    "StookePIDLaw",
    "ThresholdLaw",
    "VectorKnob",
    "claims_in",
    "first_claim_in",
    "installed_packs",
    "parse_manifest",
    "preset_files",
    "probe_pack_dirs",
    "resolve_law",
    "runtime_packs",
    "scaffold",
]
