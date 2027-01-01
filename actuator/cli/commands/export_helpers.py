"""Shared export source binding, gate-override recording, and delivery/kernel-kit exporters."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.actuators import quantize
from actuator.actuators.export import (
    ExportArtifact,
    ExportRefused,
    export_harness_bundle,
    export_kernel_kit,
)
from actuator.audit.acceptance_log import record_shipgate_acceptance
from actuator.audit.receipt import read_receipt
from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, read_json
from actuator.io.safe_tree import sha256_file

BLOCKED_RECORD = "blocked-export.json"
NOT_A_MODEL = (
    "is not a model directory (no config.json or adapter_config.json). Give a run directory, its "
    "export-adapter or export-native directory, or any save_pretrained model or LoRA adapter directory."
)


def refuse(message: str, **details: Any) -> ActuatorRefusal:
    return ActuatorRefusal(f"{message} Nothing was exported.", **details)


def _first(roots: Sequence[Path], *names: str) -> Path | None:
    for root in roots:
        for name in names:
            cand = root / name
            if cand.exists():
                return cand
    return None


def run_export_sibling(model: Path) -> Path | None:
    others = {"export-adapter": "export-native", "export-native": "export-adapter"}
    here = model.expanduser()
    if here.exists() or here.name not in others or not (here.parent / "receipt.json").is_file():
        return None
    other = here.with_name(others[here.name])
    return other if _first([other], "config.json", "adapter_config.json") else None


def resolve_local_model_dir(artifact: str | Path) -> tuple[Path, Path | None]:
    """``(model folder, run folder)`` of a run, model, or LoRA adapter folder."""
    cand = Path(artifact).expanduser()
    in_run = (cand.parent / "receipt.json").is_file()
    if any((cand / name).is_file() for name in ("config.json", "adapter_config.json")):
        return cand, cand.parent if in_run else None
    if cand.is_dir():
        found = quantize.kept_model(cand)
        if found is not None:
            return found[0], cand
        if (cand / "receipt.json").is_file():
            raise ActuatorRefusal(f"The run in {cand} kept no model (`actuator explain {cand}`).")
    sibling = run_export_sibling(cand)
    if sibling is not None:
        raise ActuatorRefusal(
            f"{cand} does not exist (this run saved {sibling}); "
            f"pass {cand.parent} or {sibling} instead."
        )
    raise ActuatorRefusal(f"{artifact} {NOT_A_MODEL}")


def check_empty_out(out: Path, *, noun: str = "a model") -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not empty, and an export never replaces {noun}. "
            "Give a new --out."
        )


def accept(report: Any) -> None:
    report.raise_if_incompatible()
    for note in report.notes:
        print(f"  warning [{note.block}]: {note.message} ({note.remedy})", file=sys.stderr)


@dataclass(frozen=True)
class Source:
    model: Path
    run: Path | None = None
    is_lora: bool = False
    blocked: bool = False

    def record_blocked(self, out: Path) -> None:
        if not self.blocked or self.run is None or (out / BLOCKED_RECORD).is_file():
            return
        run = self.run.resolve()
        what = "Conversion checks failed"
        record = str(run / "gates.json")
        digest = None
        if (run / "receipt.json").is_file():
            receipt = read_receipt(run)
            what = "Gate blocked export"
            record = f"actuator explain {run}"
            digest = ((receipt.get("export") or {}).get("kept") or {}).get("digest")
            record_shipgate_acceptance(
                run,
                receipt,
                override_reason="export_anyway",
                artifact_path=out.resolve(),
                ship_gate_decision="export_anyway_override",
            )
        atomic_write_json(
            out / BLOCKED_RECORD,
            {
                "schema": "actuator.blocked-export/v1",
                "exported_anyway": True,
                "run": str(run),
                "from": {"path": str(self.model.resolve()), "digest": digest},
                "note": f"{what}; overridden via --export-anyway (`{record}`).",
            },
        )

    def exported(
        self,
        args: Any,
        made: Sequence[tuple[ExportArtifact, str]],
        then: Sequence[str],
        *,
        beside: Mapping[str, str] | None = None,
        added: Sequence[str] = (),
    ) -> int:
        self.record_blocked(Path(args.out))
        blocked = f"; exported though gate-blocked ({BLOCKED_RECORD} beside it)"
        saved = []
        for artifact, what in made:
            saved.append(f"{artifact.path} ({what}{blocked if self.blocked else ''})")
            if args.verbose:
                facts = artifact.metadata
                saved.append(f"  {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
                if "gguf_version" in facts:
                    saved.append(f"  sha256: {sha256_file(Path(artifact.path))}")
                    saved.append(
                        f"  GGUF v{facts['gguf_version']}, {facts['tensor_count']} tensors, "
                        f"{facts.get('architecture') or what}"
                    )
        saved += [f"{p} ({w})" for p, w in (beside or {}).items() if Path(p).is_file()]
        parts = {"Saved": saved, "Added": [f"to Ollama as {n}" for n in added], "Next": then}
        print("\n".join(line for label, lines in parts.items() for line in labelled(label, lines)))
        return 0


def is_bundle_dir(path: Path) -> bool:
    return (path / "bundle_manifest.json").is_file()


def is_harness_patch_dir(path: Path) -> bool:
    return (
        _first([path], "config.json", "adapter_config.json") is None
        and _first([path], "patch_metadata.json", "patch.diff") is not None
    )


def export_delivery(args: Any, given: Path, kind: str) -> int:
    out = Path(args.out)
    check_empty_out(out)
    receipt_path = _first([given, given.parent], "receipt.json")
    ran = _first([given.parent] if is_bundle_dir(given) else [given, given.parent], "receipt.json")
    run = ran and ran.parent
    receipt = (read_json(receipt_path) if receipt_path else None) or {}
    blocked = bool((receipt.get("export") or {}).get("blocked"))
    if run is None:
        run = quantize.held_back_by(given)
        blocked = run is not None
    if run is not None and blocked:
        quantize.refuse_held(run, given, export_anyway=args.export_anyway)
    if args.export_anyway and not blocked:
        raise refuse(
            f"--export-anyway exports an artifact a run's gate blocked, and {given} was not blocked. Leave it out."
        )
    roots = [given, given / "bundle"] if run == given else [given]
    if run and run != given and is_harness_patch_dir(given):
        roots.append(run)
    config = "adapter_config.json"
    adapter = _first([given], config) or _first(
        roots, f"export-adapter/{config}", f"adapter/{config}"
    )
    patch = next(filter(is_harness_patch_dir, [given, *(r / "harness_patch" for r in roots)]), None)
    if patch is None and (kind == "harness_patch" or adapter is None):
        needs = "a LoRA adapter or a harness_patch" if kind == "bundle" else "a harness_patch"
        raise refuse(
            f"--{kind.replace('_', '-')} needs {needs} directory, and none was found under "
            f"{given}. Give the folder of a run trained with an agent harness."
        )
    verifiers = _first(roots, "verifiers/manifest.json") or (
        _first([run], "hygiene_report.json", "qualified_tasks.json") if run else None
    )
    named = [*(r / "bundle_manifest.json" for r in roots), given / config]
    scopes = [d.get("acl_scope") for d in (receipt, *(read_json(p) or {} for p in named))]
    parts: dict[str, Any] = {
        "harness_patch": patch,
        "verifiers_manifest": (read_json(verifiers) if verifiers else None) or {},
        "verdict": _first(roots, "harness_verdict.json", "verdict.json")
        or receipt.get("harness_verdict"),
        "receipt_path": receipt_path,
        "acl_scope": args.acl_scope or next((s for s in scopes if isinstance(s, str)), "org"),
    }
    try:
        made = (
            export_harness_bundle(out, format_name="harness_patch", **parts)
            if kind == "harness_patch"
            else export_harness_bundle(out, adapter_dir=adapter and adapter.parent, **parts)
        )
    except ExportRefused as exc:
        raise refuse(f"{exc}.") from exc
    what = "coupled delivery" if kind == "bundle" else "harness patch delivery"
    return Source(given, run, blocked=blocked).exported(
        args,
        [(made, f"your {what} bundle (SHA-256 verified)")],
        [f"actuator push {made.path} --repo <owner/name>"],
    )


def export_kernel_kit_cli(args: Any, given: Path) -> int:
    """Export a SHA-256 verified GPU kernel ``serving-kit/`` into ``<out>/serving-kit/``."""
    from actuator.kernels.serving_kit import verify_serving_kit

    out = Path(args.out)
    check_empty_out(out, noun="an artifact")
    kit = given / "serving-kit" if (given / "serving-kit" / "manifest.json").is_file() else given
    result = read_json(given / "kernel_opt_result.json")
    folder = given / "kernels"
    if (kit / "manifest.json").is_file() and (kit / "receipt.json").is_file():
        ok, problems = verify_serving_kit(kit)
        if not ok:
            raise refuse(
                f"The serving kit {kit} failed SHA-256 verification: {'; '.join(problems)}."
            )
        result = read_json(kit / "receipt.json") or {}
        result["modes"] = (read_json(kit / "modes.json") or {}).get("modes")
        folder = kit / "kernels"
    kernels = {
        p.stem: p.read_text(encoding="utf-8")
        for p in sorted(folder.glob("*.py"))
        if p.name not in ("__init__.py", "registry.py")
    } or (dict(result.get("kernels") or {}) if result else {})
    if result is None or not kernels:
        raise refuse(
            "--kernel-kit needs the output of `actuator kernel-opt optimize` "
            f"(kernel_opt_result.json and kernels/) or a serving-kit/, and {given} holds neither."
        )
    parity = result.get("parity") or {}
    if args.parity_receipt:
        path = Path(args.parity_receipt).expanduser()
        typed = read_json(path)
        if typed is None:
            raise refuse(f"Could not read parity receipt {path}.")
        typed = typed if "mode" in typed else typed.get("parity") or typed
        parity = typed if parity.get("mode") == "unverified" else {**parity, **typed}
    if parity.get("mode", "unverified") == "unverified":
        raise refuse(
            f"--kernel-kit needs the parity measured with the kernels served, and {given} records "
            "none. Pass --parity-receipt FILE."
        )
    try:
        made = export_kernel_kit(
            out,
            model_id=str(result.get("model_id") or "unknown-model"),
            gpu_arch=str(result.get("gpu_arch") or "sm_90"),
            kernels=kernels,
            verification_receipts=result.get("verification_receipts") or [],
            parity=parity,
            optimization_class=str(result.get("optimization_class") or "parity_preserving"),
            **{k: result.get(k) for k in ("quality_gate_receipt", "modes", "roofline")},
        )
    except ExportRefused as exc:
        raise refuse(f"{exc}.") from exc
    then = f"python3 {Path(made.path) / 'vllm' / 'launch.py'} --model {made.metadata.get('model_id')} --dry-run"
    return Source(given).exported(args, [(made, "your verified GPU kernel serving-kit")], [then])
