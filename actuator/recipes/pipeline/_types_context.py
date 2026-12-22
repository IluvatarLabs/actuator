"""Model-pinning helpers and mutable ``steps:`` pipeline artifact/provenance context."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.recipes.schema import hub_source

_STEP_FORMAT_TO_SEQ_KIND: dict[str, str] = {
    "gguf": "gguf",
    "vllm": "compressed-tensors",
    "mlx": "mlx",
    "torchao": "torchao",
}
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class QuantizedArtifactProvenance:
    artifact_path: str
    step_id: str
    fmt: str
    runtime: str
    seq_kind: str
    source_reference_16bit: str
    calibration_data: str | None = None
    training_run_dir: str | None = None
    originating_run_dir_known: bool = True


@dataclass(frozen=True)
class ArtifactRecord:
    path: Path
    kind: str
    step_id: str = ""
    originating_run_dir: Path | None = None
    originating_run_known: bool = True
    peft_adapter_path: Path | None = None
    source_reference_16bit: str | None = None
    calibration_data: str | None = None
    quantized_fmt: str | None = None
    quantized_runtime: str | None = None
    quantized_seq_kind: str | None = None
    acl_scope: str | None = None


def _is_immutable_commit_sha(revision: str | None) -> bool:
    return bool(revision and _COMMIT_SHA_RE.fullmatch(str(revision).strip()))


def _combine_model_and_revision(
    model_ref: str | Path | None, revision: str | None = None
) -> str | None:
    if model_ref is None:
        return None
    text = str(model_ref).strip()
    if not text:
        return None
    rev = str(revision or "").strip()
    if not rev or Path(text).expanduser().exists():
        return text
    if "@" in text:
        cur_repo, cur_rev = hub_source(text)
        return (
            f"{cur_repo}@{rev}"
            if (not _is_immutable_commit_sha(cur_rev) and _is_immutable_commit_sha(rev))
            else text
        )
    return f"{text}@{rev}"


def _pinned_model_from_receipt(receipt: Mapping[str, Any] | None) -> tuple[str | None, bool]:
    if not isinstance(receipt, Mapping):
        return None, False
    best_mutable: str | None = None
    cands: list[tuple[str | None, bool]] = []
    prov = receipt.get("provenance")
    orig = prov.get("original_sources") if isinstance(prov, Mapping) else None
    m_src = orig.get("model") if isinstance(orig, Mapping) else None
    if isinstance(m_src, Mapping):
        is_local = str(m_src.get("kind") or "").strip().lower() == "local"
        raw_m = next(
            (
                m_src[k].strip()
                for k in ("effective", "declared")
                if isinstance(m_src.get(k), str) and m_src[k].strip()
            ),
            None,
        )
        if (raw_m) is not None:
            cands.append(
                (
                    raw_m
                    if is_local
                    else _combine_model_and_revision(
                        raw_m, str(m_src["revision"]) if m_src.get("revision") else None
                    ),
                    is_local,
                )
            )
    tr = receipt.get("training")
    if (
        isinstance(tr, Mapping)
        and isinstance(tr.get("base_model"), str)
        and tr["base_model"].strip()
    ):
        cands.append(
            (
                _combine_model_and_revision(
                    tr["base_model"],
                    str(tr["base_model_revision"]) if tr.get("base_model_revision") else None,
                ),
                False,
            )
        )
    for ref, is_local_hint in cands:
        if not ref:
            continue
        if (
            is_local_hint
            or Path(ref).expanduser().exists()
            or _is_immutable_commit_sha(hub_source(ref)[1])
        ):
            return ref, True
        best_mutable = best_mutable or ref
    return best_mutable, False


def _same_hub_repo_upgrade(cur: str | None, cand: str | None) -> bool:
    if not cand or Path(cand).expanduser().exists():
        return False
    c_repo, c_rev = hub_source(cand)
    if not _is_immutable_commit_sha(c_rev):
        return False
    if cur is None:
        return True
    return (not Path(cur).expanduser().exists()) and hub_source(cur)[0] == c_repo


def _extract_pinned_base_ref(
    *,
    adapter_dir: Path | None = None,
    receipt: Mapping[str, Any] | None = None,
    fallback_model: str | Path | None = None,
    fallback_revision: str | None = None,
) -> str | None:
    rec_ref, rec_pinned = _pinned_model_from_receipt(receipt)
    if rec_pinned and rec_ref:
        return rec_ref
    best_mutable: str | None = rec_ref
    if adapter_dir is not None and adapter_dir.is_dir():
        for fname, is_rec in (
            (adapter_dir.parent / "receipt.json", True),
            (adapter_dir / "adapter_config.json", False),
        ):
            if not fname.is_file():
                continue
            try:
                doc = json.loads(fname.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, Mapping):
                continue
            if is_rec:
                sref, spinned = _pinned_model_from_receipt(doc)
                if (
                    spinned
                    and sref
                    and (
                        best_mutable is None
                        or Path(sref).expanduser().exists()
                        or _same_hub_repo_upgrade(best_mutable, sref)
                    )
                ):
                    return sref
                best_mutable = best_mutable or sref
            elif (
                isinstance(doc.get("base_model_name_or_path"), str)
                and doc["base_model_name_or_path"].strip()
            ):
                cand = _combine_model_and_revision(
                    doc["base_model_name_or_path"],
                    str(doc["revision"]) if doc.get("revision") else None,
                )
                if cand and (
                    (best_mutable is None and Path(cand).expanduser().exists())
                    or _same_hub_repo_upgrade(best_mutable, cand)
                ):
                    return cand
                best_mutable = best_mutable or cand
    fb = _combine_model_and_revision(fallback_model, fallback_revision)
    return (
        fb if (best_mutable is None or _same_hub_repo_upgrade(best_mutable, fb)) else best_mutable
    )


@dataclass
class PipelineContext:
    """Mutable provenance and artifact handoff state across ``steps:`` pipeline execution."""

    behavioral_baseline: str | None = None
    reference_16bit: str | None = None
    pre_prune_reference: str | None = None
    latest_16bit_model_path: Path | None = None
    latest_adapter_path: Path | None = None
    latest_training_run_dir: Path | None = None
    latest_quantized_artifact: Path | None = None
    latest_quantized_format: str | None = None
    latest_quantized_runtime: str | None = None
    latest_quantized_seq_kind: str | None = None
    latest_active_kind: str | None = None
    active_weight: ArtifactRecord | None = None
    vocab_trim: dict[str, Any] | None = None
    vocab_trim_keep_ids: list[int] | None = None
    artifacts_by_key: dict[tuple[str, str], ArtifactRecord] = field(default_factory=dict)
    artifacts_by_path: dict[str, ArtifactRecord] = field(default_factory=dict)
    quantized_provenance_by_path: dict[str, QuantizedArtifactProvenance] = field(
        default_factory=dict
    )
    quantized_provenance_by_step: dict[str, QuantizedArtifactProvenance] = field(
        default_factory=dict
    )

    def _index_record(self, rec: ArtifactRecord) -> None:
        if rec.step_id:
            self.artifacts_by_key[(rec.step_id, rec.kind)] = rec
        self.artifacts_by_path[str(rec.path)] = rec
        with contextlib.suppress(OSError):
            self.artifacts_by_path[str(rec.path.expanduser().resolve())] = rec

    def register_artifact(self, rec: ArtifactRecord, *, set_active: bool = True) -> ArtifactRecord:
        self._index_record(rec)
        if rec.kind == "lora_gguf" and rec.peft_adapter_path is not None:
            self._index_record(
                ArtifactRecord(
                    path=rec.peft_adapter_path,
                    kind="adapter",
                    step_id=rec.step_id,
                    originating_run_dir=rec.originating_run_dir,
                    originating_run_known=rec.originating_run_known,
                    peft_adapter_path=rec.peft_adapter_path,
                    acl_scope=rec.acl_scope,
                )
            )
        if not set_active:
            return rec
        if rec.kind == "merged":
            self.active_weight = rec
            self.latest_16bit_model_path = rec.path
            self.reference_16bit = str(rec.path)
            self.latest_adapter_path = None
            self.latest_active_kind = "16bit"
            if rec.originating_run_known:
                self.latest_training_run_dir = rec.originating_run_dir
        elif rec.kind in ("adapter", "lora_gguf"):
            self.active_weight = rec
            self.latest_adapter_path = rec.path if rec.kind == "adapter" else rec.peft_adapter_path
            self.latest_active_kind = "adapter"
            if rec.originating_run_known:
                self.latest_training_run_dir = rec.originating_run_dir
        elif rec.kind in _STEP_FORMAT_TO_SEQ_KIND:
            self._activate_quantized(rec)
        return rec

    def _activate_quantized(self, rec: ArtifactRecord) -> None:
        fmt = rec.quantized_fmt or rec.kind
        runtime = rec.quantized_runtime or (rec.quantized_fmt or rec.kind)
        seq_kind = rec.quantized_seq_kind or _STEP_FORMAT_TO_SEQ_KIND.get(fmt, fmt)
        self.active_weight = rec
        self.latest_quantized_artifact = rec.path
        self.latest_quantized_format = fmt
        self.latest_quantized_runtime = runtime
        self.latest_quantized_seq_kind = seq_kind
        self.latest_adapter_path = None
        self.latest_active_kind = "quantized"
        prov = QuantizedArtifactProvenance(
            artifact_path=str(rec.path),
            step_id=rec.step_id,
            fmt=fmt,
            runtime=runtime,
            seq_kind=seq_kind,
            source_reference_16bit=str(
                rec.source_reference_16bit or self.reference_16bit or ""
            ).strip(),
            calibration_data=rec.calibration_data,
            training_run_dir=str(rec.originating_run_dir)
            if rec.originating_run_dir is not None
            else None,
            originating_run_dir_known=rec.originating_run_known,
        )
        with contextlib.suppress(OSError):
            self.quantized_provenance_by_path[str(rec.path.expanduser().resolve())] = prov
        self.quantized_provenance_by_path[str(rec.path)] = prov
        if rec.step_id:
            self.quantized_provenance_by_step[rec.step_id] = prov

    def lookup_artifact(
        self, *, step_id: str | None = None, kind: str | None = None, path: str | Path | None = None
    ) -> ArtifactRecord | None:
        if step_id and kind and (step_id, kind) in self.artifacts_by_key:
            return self.artifacts_by_key[(step_id, kind)]
        if path is not None:
            raw = str(path)
            if raw in self.artifacts_by_path:
                return self.artifacts_by_path[raw]
            with contextlib.suppress(OSError):
                resolved = str(Path(raw).expanduser().resolve())
                if resolved in self.artifacts_by_path:
                    return self.artifacts_by_path[resolved]
        if step_id and not kind:
            for cand_k in (
                "merged",
                "adapter",
                "lora_gguf",
                "gguf",
                "vllm",
                "mlx",
                "torchao",
                "cartridge_bundle",
                "decision_bundle",
                "router_bundle",
                "reward_head_bundle",
            ):
                if (step_id, cand_k) in self.artifacts_by_key:
                    return self.artifacts_by_key[(step_id, cand_k)]
        return None

    def capture_initial_baseline(
        self, model_ref: str | Path | None, *, revision: str | None = None
    ) -> None:
        if self.behavioral_baseline is not None:
            return
        combined = _combine_model_and_revision(model_ref, revision)
        if combined:
            self.behavioral_baseline = combined
            if self.reference_16bit is None:
                self.reference_16bit = combined

    def pin_initial_baseline(
        self, pinned_ref: str | Path | None, *, revision: str | None = None
    ) -> None:
        combined = _combine_model_and_revision(pinned_ref, revision)
        if not combined:
            return
        if self.behavioral_baseline is None:
            self.capture_initial_baseline(combined)
            return
        cur = self.behavioral_baseline
        if Path(cur).expanduser().exists():
            return
        cur_repo, cur_rev = hub_source(cur)
        if _is_immutable_commit_sha(cur_rev):
            return
        new_repo, new_rev = hub_source(combined)
        if (
            new_repo == cur_repo
            and new_rev
            and (cur_rev is None or _is_immutable_commit_sha(new_rev))
        ):
            self.behavioral_baseline = f"{new_repo}@{new_rev}"
            if self.reference_16bit == cur:
                self.reference_16bit = self.behavioral_baseline

    def record_16bit(
        self,
        path: str | Path,
        *,
        step_id: str = "",
        training_run_dir: Path | None = None,
        originating_run_known: bool | None = None,
        acl_scope: str | None = None,
    ) -> ArtifactRecord:
        run_known = (
            originating_run_known
            if originating_run_known is not None
            else (training_run_dir is not None)
        )
        return self.register_artifact(
            ArtifactRecord(
                path=Path(path),
                kind="merged",
                step_id=step_id,
                originating_run_dir=training_run_dir,
                originating_run_known=run_known,
                acl_scope=acl_scope,
            )
        )

    def record_adapter(
        self,
        path: str | Path,
        *,
        step_id: str = "",
        training_run_dir: Path | None = None,
        originating_run_known: bool | None = None,
        acl_scope: str | None = None,
    ) -> ArtifactRecord:
        resolved = Path(path)
        run_known = (
            originating_run_known
            if originating_run_known is not None
            else (training_run_dir is not None)
        )
        return self.register_artifact(
            ArtifactRecord(
                path=resolved,
                kind="adapter",
                step_id=step_id,
                originating_run_dir=training_run_dir,
                originating_run_known=run_known,
                peft_adapter_path=resolved,
                acl_scope=acl_scope,
            )
        )

    def record_lora_gguf(
        self,
        path: str | Path,
        *,
        step_id: str = "",
        peft_adapter_path: Path | None = None,
        training_run_dir: Path | None = None,
        originating_run_known: bool = True,
        acl_scope: str | None = None,
    ) -> ArtifactRecord:
        return self.register_artifact(
            ArtifactRecord(
                path=Path(path),
                kind="lora_gguf",
                step_id=step_id,
                originating_run_dir=training_run_dir,
                originating_run_known=originating_run_known,
                peft_adapter_path=peft_adapter_path,
                acl_scope=acl_scope,
            )
        )

    def record_quantized(
        self,
        path: str | Path,
        *,
        step_id: str = "",
        fmt: str,
        runtime: str | None = None,
        seq_kind: str | None = None,
        source_reference_16bit: str | None = None,
        calibration_data: str | None = None,
        training_run_dir: Path | str | None = None,
        originating_run_known: bool = True,
        acl_scope: str | None = None,
    ) -> ArtifactRecord:
        return self.register_artifact(
            ArtifactRecord(
                path=Path(path),
                kind=fmt,
                step_id=step_id,
                originating_run_dir=Path(training_run_dir)
                if training_run_dir is not None
                else None,
                originating_run_known=originating_run_known,
                source_reference_16bit=str(
                    source_reference_16bit or self.reference_16bit or ""
                ).strip(),
                calibration_data=calibration_data,
                quantized_fmt=fmt,
                quantized_runtime=runtime or fmt,
                quantized_seq_kind=seq_kind or _STEP_FORMAT_TO_SEQ_KIND.get(fmt, fmt),
                acl_scope=acl_scope,
            )
        )

    def lookup_quantized_provenance(
        self, *, step_id: str | None = None, artifact_path: str | Path | None = None
    ) -> QuantizedArtifactProvenance | None:
        if step_id and step_id in self.quantized_provenance_by_step:
            return self.quantized_provenance_by_step[step_id]
        if artifact_path is not None:
            raw = str(artifact_path)
            if raw in self.quantized_provenance_by_path:
                return self.quantized_provenance_by_path[raw]
            try:
                resolved = str(Path(raw).expanduser().resolve())
            except OSError:
                resolved = raw
            return self.quantized_provenance_by_path.get(resolved)
        return None

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "behavioral_baseline": self.behavioral_baseline,
            "reference_16bit": self.reference_16bit,
            "pre_prune_reference": self.pre_prune_reference,
            "latest_16bit_model_path": str(self.latest_16bit_model_path)
            if self.latest_16bit_model_path
            else None,
            "latest_quantized_artifact": str(self.latest_quantized_artifact)
            if self.latest_quantized_artifact
            else None,
            "latest_quantized_format": self.latest_quantized_format,
            "latest_quantized_runtime": self.latest_quantized_runtime,
        }
