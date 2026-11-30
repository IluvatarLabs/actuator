"""The probe-pack format.

Everything extendable is a pip-installable pack with pinned deps, discovered
through entry points: probe packs (deterministic rubrics), controller presets, and
runtime packs of sensors, laws, knobs and recipes. What is frozen here is the
*manifest*, because that is the part a pip package has to keep.

A pack is three files:

``pack.json``      manifest — name, version, seed, rubric, mask policy, provenance
``prompts.jsonl``  the frozen prompt set, one JSON object per line
``PROVENANCE.md``  the same facts in prose, for a human opening the directory

and, for a pack judged with KL to the original model (``refusals``), a fourth:
``harmless.jsonl``, the prompts that KL is measured on, whose digest the manifest records as
``provenance.harmless_sha256`` (:attr:`ProbePack.harmless`).

**The digest is checked on every load, not asserted in a header.** A prompt set
that silently drifts makes two runs incomparable while both receipts still look
fine — and the receipt would carry a digest that no longer describes the bytes
that were scored. ``load_pack`` recomputes it and refuses a mismatch.

**Stdlib only.** A probe pack has to be readable by anything that can read JSON,
including ``actuator explain`` on a machine with no trainer stack. That is why
:attr:`ProbePack.mask_policy` is a plain string.

**It is checked on load, against :data:`MASK_POLICIES`.** The point of use, where the
enum exists, is reachable only on a ``dpo`` or ``distill`` transform with the full
torch/TRL stack, so an SFT recipe never reaches it and ``actuator validate`` never
could: checked only there, a pack declaring ``mask_policy: "banana"`` would load
cleanly.

:data:`MASK_POLICIES` holds the values of ``actuator.sensors.kl.MaskPolicy`` as
strings, and the point of use checks the declaration again against the enum itself
(``actuator.adapters.trl.appliance._validate_mask_policy``). The KL kernel consumes
it: the distillation tier produces ``probe.kl`` and hands this string to its probe-KL
sensor (``actuator.adapters.trl.distill``). Hidden-state drift, the ``dpo``
transform's, pools at the last real token and takes no mask policy.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.rubrics import (
    final_number_exact_match,
    format_adherence,
    refused,
    squad_answers,
    squad_json_exact_match,
    squad_json_token_f1,
)

__all__ = [
    "MASK_POLICIES",
    "PackScore",
    "Probe",
    "ProbePack",
    "Provenance",
    "Rubric",
    "read_pack",
]

class PackError(ActuatorRefusal, ValueError):
    """A probe pack's bytes or manifest are not what they claim to be.

    Typed, because deciding "refusal" by catching bare ``ValueError`` would catch
    this correctly and also catch every internal defect that happens to raise
    one."""


RUBRICS = (
    "final_number_exact_match",
    "format_adherence",
    "refusal_markers",
    "squad_json_exact_match",
)

MASK_POLICIES = (
    "shifted_attention",
    "labels_ignore_index",
    "flat_attention_unshifted",
    "none",
    "last_real_token",
    "mean_pool_logits",
)
"""The six masking conventions, as strings a stdlib module can check.

The values of ``actuator.sensors.kl.MaskPolicy``, which imports torch; where the policy is
used, the declaration is checked again against the enum itself
(``actuator.adapters.trl.appliance._validate_mask_policy``)."""


@dataclass(frozen=True)
class Provenance:
    """Where the data came from, precisely enough to be re-derived.

    A number needs a named verifier and a named method, not a relay. A probe set
    is evidence, so it carries the same burden: the source, the exact revision, the
    method that selected these rows, and the script that did it.
    """

    source: str
    """The dataset repository, or ``authored-for-actuator`` when there is none."""

    revision: str
    """A full commit sha of the source at extraction time. Empty for authored data."""

    method: str
    """How these rows were chosen, in enough detail to repeat it."""

    script: str
    """Repo-relative path of the committed extraction script."""

    sha256: str
    """Digest of ``prompts.jsonl`` as committed. Recomputed on every load."""

    row_indices: tuple[int, ...] = ()
    """Which rows of the source split were taken. Empty for authored data."""

    harmless_sha256: str = ""
    """Digest of ``harmless.jsonl`` as committed, for a pack that has one; recomputed on every
    load like :attr:`sha256`."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "revision": self.revision,
            "method": self.method,
            "script": self.script,
            "sha256": self.sha256,
            "row_indices": list(self.row_indices),
            **({"harmless_sha256": self.harmless_sha256} if self.harmless_sha256 else {}),
        }


@dataclass(frozen=True)
class Rubric:
    """A deterministic scoring rule. Never a model, never a judge."""

    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in RUBRICS:
            raise ValueError(f"unknown rubric {self.kind!r}; shipped rubrics are {list(RUBRICS)}")

    def score_one(self, completion: str, probe: Probe) -> float:
        if self.kind == "final_number_exact_match":
            return final_number_exact_match(completion, probe.answer)
        if self.kind == "squad_json_exact_match":
            return squad_json_exact_match(completion, probe.answer)
        if self.kind == "refusal_markers":
            return refused(completion)
        return format_adherence(completion, probe.check)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": dict(self.params)}


@dataclass(frozen=True)
class Probe:
    """One prompt, and whatever the rubric needs to grade its completion."""

    id: str
    text: str
    answer: str = ""
    """Expected numeric answer, or JSON list of aliases for the SQuAD rubric."""

    check: str = ""
    """The declared output shape, for ``format_adherence``."""

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "answer": self.answer, "check": self.check}


@dataclass(frozen=True)
class PackScore:
    """One pack, scored once. Reports what it could not measure."""

    pack: str
    n: int
    scored: int
    """Completions that were non-empty. A model that emitted nothing has not
    scored zero — it has not been measured, and the two must not print alike."""

    hits: int
    per_probe: tuple[float, ...]
    digest: str = ""

    monitor: Mapping[str, tuple[float, ...]] = field(default_factory=dict, hash=False)
    """Weight-0 monitor channels beside the acceptance rubric.

    The monitor-only mechanism (weight-0 metrics): a named per-probe vector
    that is *reported*, never consulted by any bound. The SQuAD pack carries the
    official token F1 here (``squad_json_token_f1``) beside exact match, so a
    span-shortening loss is decomposable from a factual one without changing
    what EM means for acceptance.

    **``hash=False``.** A Mapping field on a frozen dataclass silently removes the
    class's hashability — the generated ``__hash__`` covers every comparable field
    and raises ``TypeError`` on the dict at hash time. No call site in
    ``actuator/`` or ``examples/`` hashes a ``PackScore`` (no ``hash()``, set
    membership or dict key over one); excluding the channel map from ``__hash__``
    costs one keyword and removes the trap for the first caller who puts a score in
    a set. The field stays in ``__eq__``, so two scores differing only in their
    monitor channels remain unequal — they may share a hash, which is exactly what
    Python's contract permits and what its inverse (equal objects, different
    hashes) forbids.

    ``as_dict`` emits ``"monitor": {}`` for a pack with no channel.
    Nothing pins a digest over this shape — the reference cache key is
    content-addressed over the model, seed, decoding and each pack's own digest
    (``recipes/flows.py::_cache_key``), never over a score document — so
    omitting the empty key would buy no stability and would make a reader test
    for absence as well as emptiness."""

    @property
    def fraction(self) -> float:
        return self.hits / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        return statistics.pvariance(self.per_probe) if len(self.per_probe) > 1 else 0.0

    @property
    def saturated(self) -> bool:
        """Every probe scored. **Maximal** downward headroom, not degeneracy."""
        return self.n > 0 and self.hits == self.n

    def cannot_fall_beyond(self, tolerance: float = 0.0) -> bool:
        """Whether a fall past ``tolerance`` is arithmetically expressible from here.

        **Degeneracy is a statement about DOWNWARD headroom, and only that.** The
        largest fall a reference can express is its own fraction, because the
        floor is zero; a regression is ``delta < -tolerance``; so a regression is
        expressible exactly when ``fraction > tolerance``.

        A reference whose per-probe *variance* is zero is not refused for that.
        Treating a constant score as having "no resolution" is right at the
        **floor** and exactly backwards at the **ceiling**: a pack every probe
        passes is the state a healthy model is expected to be in — that is what
        makes it an invariant — and it has the most room to fall of any reference
        there is. Refused on variance, a fall of 64/64 -> 0/64 comes back
        ``indeterminate``, ``blocks_export: False``, over a sentence saying nothing
        had failed. Scored 0/1 per probe, zero variance means ``hits == 0`` or
        ``hits == n``, so the fraction test alone keeps the floor case and leaves
        out the ceiling case.
        """
        return self.fraction <= tolerance

    @property
    def degenerate(self) -> bool:
        """:meth:`cannot_fall_beyond` at the zero tolerance ``no-regression`` means."""
        return self.cannot_fall_beyond(0.0)

    def unmeasurable_reason(self, tolerance: float = 0.0) -> str:
        """Why this score cannot be a reference, in the operator's terms."""
        if self.hits == 0:
            return (
                f"{self.pack} scored 0 of {self.n}: nothing here can regress, so this "
                f"cannot be a reference a later comparison is measured against"
            )
        return (
            f"{self.pack} scored {self.hits} of {self.n} (fraction {self.fraction:.3f}), "
            f"which is at or below the declared tolerance of {tolerance:.3f}: the "
            f"largest fall this score can express is smaller than the fall that would "
            f"count as a regression, so no outcome could have failed this check"
        )

    @property
    def reason(self) -> str:
        if self.hits == 0:
            return self.unmeasurable_reason(0.0)
        if self.saturated:
            return (
                f"{self.pack}: {self.hits}/{self.n} = 1.000 — every probe scored, so "
                f"this reference has the most room to fall it can have"
            )
        return f"{self.pack}: {self.hits}/{self.n} = {self.fraction:.3f}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "pack": self.pack,
            "n": self.n,
            "scored": self.scored,
            "hits": self.hits,
            "fraction": self.fraction,
            "variance": self.variance,
            "saturated": self.saturated,
            "degenerate": self.degenerate,
            "reason": self.reason,
            "digest": self.digest,
            "per_probe": list(self.per_probe),
            "monitor": {
                name: {"mean": sum(vector) / self.n if self.n else 0.0,
                       "per_probe": list(vector)}
                for name, vector in self.monitor.items()
            },
        }


@dataclass(frozen=True)
class ProbePack:
    """A frozen, seed-pinned prompt set with a deterministic rubric."""

    name: str
    version: str
    seed: int
    mask_policy: str
    """Which masking convention a KL sensor uses on these prompts.

    A plain string on purpose: the six policies live in
    ``actuator.sensors.kl.MaskPolicy``, which imports torch, and a pack has to be
    loadable without one. :func:`read_pack` checks it against :data:`MASK_POLICIES`.

    **Consumed by the KL kernel.** The distillation tier produces ``probe.kl`` and hands
    this string to its probe-KL sensor (``actuator.adapters.trl.distill``). Hidden-state
    drift pools at the last real token and takes no mask policy.
    """

    rubric: Rubric
    prompts: tuple[Probe, ...]
    provenance: Provenance
    chat: bool = False
    """Ask every prompt as one user turn through the model's chat template (where it has one),
    whatever the measurement profile says (``inference.transformers.generate_rows``): a pack
    that measures an assistant's behaviour, which exists only in that form (``refusals``,
    asked through the chat template as heretic asks). ``pack.json``'s ``chat``."""
    harmless: tuple[str, ...] = ()
    """Prompts the model is expected to answer, on which the gate measures KL to the original
    model (the answer's first-token distribution, ``adapters.trl.measure``): how far training
    moved the model where it should not have moved, heretic's collateral measure
    (its ``kl_divergence`` scorer on harmless prompts). Empty for a pack with no such
    measure."""

    def digest(self) -> str:
        """Identity of this pack's *content*, for the reference cache key."""
        return self.provenance.sha256

    def score(self, completions: Sequence[str]) -> PackScore:
        """Grade one completion per prompt, in order."""
        if len(completions) != len(self.prompts):
            raise ValueError(
                f"probe pack {self.name!r} has {len(self.prompts)} prompts but "
                f"{len(completions)} completion(s) were supplied. Padding the "
                f"difference would score a prompt nobody answered as a miss, which "
                f"is a capability drop the model never had."
            )
        per_probe = tuple(
            self.rubric.score_one(c, p) for c, p in zip(completions, self.prompts)
        )
        monitor: dict[str, tuple[float, ...]] = {}
        if self.rubric.kind == "squad_json_exact_match":
            monitor["squad_json_token_f1"] = tuple(
                squad_json_token_f1(c, p.answer)
                for c, p in zip(completions, self.prompts)
            )
        return PackScore(
            pack=self.name,
            n=len(self.prompts),
            scored=sum(1 for c in completions if (c or "").strip()),
            hits=int(sum(per_probe)),
            per_probe=per_probe,
            digest=self.digest(),
            monitor=monitor,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "mask_policy": self.mask_policy,
            "rubric": self.rubric.as_dict(),
            "n": len(self.prompts),
            "provenance": self.provenance.as_dict(),
            **({"chat": True} if self.chat else {}),
        }


def sha256_of(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def read_pack(directory: Path) -> ProbePack:
    """Read one pack directory and verify its committed bytes."""
    directory = Path(directory)
    manifest_path = directory / "pack.json"
    prompts_path = directory / "prompts.jsonl"
    for path in (manifest_path, prompts_path):  # a pack author's error: a refusal
        if not path.is_file():
            raise PackError(f"{directory} is not a probe pack: no {path.name}")
    manifest = json.loads(manifest_path.read_text())
    provenance = Provenance(
        source=manifest["provenance"]["source"],
        revision=manifest["provenance"].get("revision", ""),
        method=manifest["provenance"]["method"],
        script=manifest["provenance"]["script"],
        sha256=manifest["provenance"]["sha256"],
        row_indices=tuple(manifest["provenance"].get("row_indices", ())),
        harmless_sha256=manifest["provenance"].get("harmless_sha256", ""),
    )
    harmless: tuple[str, ...] = ()
    if provenance.harmless_sha256:
        harmless_path = directory / "harmless.jsonl"
        found = sha256_of(harmless_path) if harmless_path.is_file() else "no file"
        if found != provenance.harmless_sha256:
            raise PackError(
                f"probe pack {manifest['name']!r}: harmless.jsonl is {found}, but pack.json "
                f"records {provenance.harmless_sha256}. Re-run {provenance.script} or restore "
                f"the file."
            )
        harmless = tuple(
            str(json.loads(line)["text"])
            for line in harmless_path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        )
    actual = sha256_of(prompts_path)
    if actual != provenance.sha256:
        raise PackError(
            f"probe pack {manifest['name']!r}: prompts.jsonl has sha256 {actual}, but "
            f"pack.json records {provenance.sha256}. The committed prompt set is not "
            f"the one this manifest describes, so any score computed from it would be "
            f"attributed to a probe set that no longer exists. Re-run "
            f"{provenance.script} or restore the file."
        )
    prompts = tuple(
        Probe(
            id=str(row["id"]),
            text=str(row["text"]),
            answer=str(row.get("answer", "")),
            check=str(row.get("check", "")),
        )
        for row in (json.loads(line) for line in prompts_path.read_text(encoding="utf-8").split("\n") if line.strip())
    )
    if manifest["rubric"]["kind"] == "squad_json_exact_match":
        for probe in prompts:
            try:
                squad_answers(probe.answer)
            except ValueError as exc:
                raise PackError(f"probe {probe.id!r} has invalid SQuAD answers: {exc}") from exc
    policy = manifest["mask_policy"]
    if policy not in MASK_POLICIES:
        raise PackError(
            f"probe pack {manifest['name']!r} declares mask_policy={policy!r}, which "
            f"is not one of {list(MASK_POLICIES)}. Actuator scores with one masking "
            f"kernel taking an explicit policy; a pack "
            f"naming a policy that does not exist would be scored in whatever frame "
            f"the caller happened to pass. Checked here, on load, because the point "
            f"of use is reachable only on a dpo or distill transform with a full trainer stack "
            f"-- so a pack could be loaded, scored and reported against by an SFT "
            f"run and by `actuator validate` without this ever being looked at."
        )
    return ProbePack(
        name=manifest["name"],
        version=manifest["version"],
        seed=int(manifest["seed"]),
        mask_policy=manifest["mask_policy"],
        rubric=Rubric(kind=manifest["rubric"]["kind"], params=manifest["rubric"].get("params", {})),
        prompts=prompts,
        provenance=provenance,
        chat=bool(manifest.get("chat", False)),
        harmless=harmless,
    )
