"""StepRunState ACL enforcement, specialist verification, input/model resolution, and runners."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.receipt import write_receipt
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_bytes
from actuator.recipes.pipeline.types import (
    ArtifactRecord,
    FlowError,
    local_dataset_path,
    looks_like_local_dataset_path,
)
from actuator.recipes.pipeline.validate import (
    _step_uses_acl_filter_placeholder,
    _step_uses_company_brain_placeholder,
)
from actuator.recipes.pipeline.vllm_client import (
    _bridge_run_id,
    _resolve_pipeline_task_dirs,
    _served_models,
)
from actuator.recipes.stages import (
    StepSpec,
    acl_allows_target,
    parse_step_input_ref,
    validate_acl_scope,
)

_BARE_STEP_ARTIFACT_ORDER: tuple[str, ...] = (
    "decision_bundle",
    "router_bundle",
    "reward_head_bundle",
    "cartridge_bundle",
    "gguf",
    "vllm",
    "mlx",
    "torchao",
    "lora_gguf",
    "merged",
    "adapter",
    "serving_kit",
    "verdict",
    "harness_patch",
    "traces",
    "qualified_split",
    "acl_filtered_dataset",
    "company_brain_dataset",
    "bundle",
)


class _StepResolveMixin:
    """ACL, specialist-bundle, input/artifact resolution, and rollout-runner methods for StepRunState."""

    pipeline: Any
    enabled_steps: list[StepSpec]
    artifacts: dict[tuple[str, str], Path | None]
    objects: dict[tuple[str, str], Any]
    task_dirs_cache: dict[str, dict[str, Path]]
    pipeline_ctx: Any
    synthesized_tasks_dir: Path | None
    acl_filtered_path: Path | None
    company_brain_dataset_path: Path | None
    step_acl_scopes: dict[str, str]
    latest_acl_filter_acl: str | None
    latest_company_brain_acl: str | None
    trained_reasoning_by_step: dict[str, dict[str, Any]]
    served_by_vllm: dict[str, bool]
    rollout_concurrency: dict[str, int]
    bridges_used: list[Any]
    harnesses_used: set[str]
    managed_vllm_base: str | None
    llm_url: str | None
    rollout_runner: Any | None

    def prev_step_ids(self) -> set[str]:
        raise NotImplementedError

    def read_artifact_acl(self, path: Path | None) -> str | None:
        if path is None:
            return None
        cands = (
            [
                path / "bundle_manifest.json",
                path / "receipt.json",
                path / "adapter_config.json",
                path.parent / "receipt.json",
            ]
            if path.is_dir()
            else [path.parent / "receipt.json"]
        )
        for cand in cands:
            if not cand.is_file():
                continue
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, Mapping):
                raw = doc.get("acl_scope") or (
                    doc["traded"].get("acl_scope")
                    if isinstance(doc.get("traded"), Mapping)
                    else None
                )
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        return None

    def stamp_specialist_acl(
        self, bundle_dir: Path, acl_val: str, receipt_path: Path | None = None
    ) -> None:
        norm_acl = validate_acl_scope(acl_val)
        mf_path = bundle_dir / "bundle_manifest.json"
        new_sha: str | None = None
        if mf_path.is_file() and not mf_path.is_symlink():
            try:
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                mf = None
            if isinstance(mf, dict):
                mf["acl_scope"] = norm_acl
                encoded = (json.dumps(mf, indent=2, sort_keys=True) + "\n").encode("utf-8")
                atomic_write_bytes(mf_path, encoded)
                new_sha = hashlib.sha256(encoded).hexdigest()
        if receipt_path is not None and receipt_path.is_file():
            try:
                rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec = None
            if isinstance(rec, dict):
                rec["acl_scope"] = norm_acl
                if new_sha is not None:
                    rec["bundle_manifest_sha256"] = new_sha
                write_receipt(receipt_path.parent, rec)

    def collect_input_acl_sources(
        self, step: StepSpec, prev_ids: set[str]
    ) -> list[tuple[str, str]]:
        sources: list[tuple[str, str]] = []
        for in_k, ref in step.inputs.items():
            parsed = parse_step_input_ref(ref, known_step_ids=prev_ids)
            if parsed is None:
                continue
            if parsed[0] == "step" and parsed[1] in self.step_acl_scopes:
                sources.append((f"{in_k}:{parsed[1]}", self.step_acl_scopes[parsed[1]]))
            elif parsed[0] == "path":
                lit = self.read_artifact_acl(parsed[1])
                if lit:
                    sources.append((f"{in_k}:{parsed[1]}", lit))
        if _step_uses_acl_filter_placeholder(step) and self.latest_acl_filter_acl:
            sources.append(("$acl_filter", self.latest_acl_filter_acl))
        if _step_uses_company_brain_placeholder(step) and self.latest_company_brain_acl:
            sources.append(("$company_brain", self.latest_company_brain_acl))
        return sources

    def enforce_consumed_acls(
        self, step: StepSpec, target_raw: str, consumed: Sequence[tuple[str, str]]
    ) -> str:
        target = validate_acl_scope(target_raw)
        for src_lbl, src_raw in consumed:
            try:
                src = validate_acl_scope(src_raw)
            except ValueError:
                src = src_raw
            if not acl_allows_target(src, target):
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} ({step.kind}, acl_scope={target!r}) consumes "
                        f"{src_lbl} scoped to {src!r}, which would widen access across ACL "
                        "boundaries."
                    ),
                    code="acl_scope_leak",
                    facts={
                        "step_id": step.id,
                        "source": src_lbl,
                        "source_acl_scope": src,
                        "destination_acl_scope": target,
                    },
                )
        return target

    def detect_specialist_bundle_kind(self, cand: Path | None) -> str | None:
        if cand is None or not cand.is_dir():
            return None
        mf_p = cand / "bundle_manifest.json"
        if mf_p.is_file():
            with contextlib.suppress(OSError, ValueError):
                mf = json.loads(mf_p.read_text(encoding="utf-8"))
                if isinstance(mf, Mapping):
                    sp = str(mf.get("kind") or "").strip().lower()
                    if (sp) in ("decision", "router", "cartridge", "reward_head"):
                        return f"{sp}_bundle"
        for fname, kind in (
            ("cartridge_config.json", "cartridge_bundle"),
            ("cartridge.safetensors", "cartridge_bundle"),
            ("decision_config.json", "decision_bundle"),
            ("router_config.json", "router_bundle"),
            ("reward_head_config.json", "reward_head_bundle"),
        ):
            if (cand / fname).is_file():
                return kind
        return None

    def copy_verified_specialist_bundle(self, src: Path, dst: Path, sp_kind: str) -> dict[str, Any]:
        from actuator.adapters.specialist.policy import (
            BUNDLE_MANIFEST_FILENAME,
            IntegrityError,
            verify_bundle_manifest,
        )

        if sp_kind == "cartridge_bundle":
            from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

            verified = verify_cartridge_bundle(src, include_bytes=True)
        elif sp_kind == "reward_head_bundle":
            from actuator.adapters.specialist.reward_head import verify_reward_head_bundle

            verified = verify_reward_head_bundle(src, include_bytes=True)
        elif sp_kind in ("decision_bundle", "router_bundle"):
            verified = verify_bundle_manifest(
                src, expected_kind=sp_kind.removesuffix("_bundle"), include_bytes=True
            )
        else:
            raise IntegrityError(f"Unsupported specialist bundle kind {sp_kind!r}.")
        files = verified.get("verified_files")
        if not isinstance(files, Mapping) or not files:
            raise IntegrityError(
                f"Specialist bundle {src} verification returned no verified file payloads."
            )
        mf_bytes = (src / BUNDLE_MANIFEST_FILENAME).read_bytes()
        if hashlib.sha256(mf_bytes).hexdigest() != verified.get("manifest_sha256"):
            raise IntegrityError(
                f"{BUNDLE_MANIFEST_FILENAME} in {src} changed during verification."
            )
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        dst_root = dst.resolve()
        for rel, payload in files.items():
            target_f = (dst / str(rel).replace("\\", "/").lstrip("/")).resolve()
            try:
                target_f.relative_to(dst_root)
            except ValueError:
                raise IntegrityError(
                    f"Declared specialist file {rel!r} escapes destination directory."
                ) from None
            target_f.parent.mkdir(parents=True, exist_ok=True)
            target_f.write_bytes(payload)
        (dst / BUNDLE_MANIFEST_FILENAME).write_bytes(mf_bytes)
        return verified

    def get_task_dirs(self, dataset_spec: str) -> dict[str, Path]:
        if dataset_spec not in self.task_dirs_cache:
            self.task_dirs_cache[dataset_spec] = _resolve_pipeline_task_dirs(dataset_spec)
        return self.task_dirs_cache[dataset_spec]

    def resolve_dataset_spec(self, raw_spec: Any, *, fallback: str = "") -> str:
        text = str(raw_spec or "").strip()
        if text == "$task_synth":
            if self.synthesized_tasks_dir is None:
                raise FlowError(
                    "dataset='$task_synth' requires a prior task_synth step to have completed."
                )
            return f"local:{self.synthesized_tasks_dir}"
        if text == "$acl_filter":
            if self.acl_filtered_path is None:
                raise FlowError(
                    "dataset='$acl_filter' requires a prior acl_filter step to have completed."
                )
            return str(self.acl_filtered_path)
        if text == "$company_brain":
            if self.company_brain_dataset_path is None:
                raise FlowError(
                    (
                        "dataset='$company_brain' requires a prior company_brain step to "
                        "have completed."
                    )
                )
            return str(self.company_brain_dataset_path)
        if text:
            return text
        if fallback:
            return fallback
        return (
            f"local:{self.synthesized_tasks_dir}" if self.synthesized_tasks_dir is not None else ""
        )

    def resolve_data_file_spec(
        self, raw_spec: Any, *, step_id: str, field_name: str = "data"
    ) -> str | None:
        if raw_spec is None:
            return None
        text = self.resolve_dataset_spec(raw_spec)
        if not text:
            return None
        if text.startswith("example:") or looks_like_local_dataset_path(text):
            resolved = local_dataset_path(text)
            if resolved is not None:
                return str(resolved)
        return text

    def _lookup_step_value(self, from_id: str, art: str, *, prefer_objects: bool) -> Any:
        cands = (
            (art, art.lower().replace("-", "_")) if art.lower().replace("-", "_") != art else (art,)
        )
        for ak in cands:
            if prefer_objects:
                val = self.objects.get((from_id, ak))
                if val is not None:
                    return val
                val = self.artifacts.get((from_id, ak))
                if val is not None:
                    return val
            else:
                ap = self.artifacts.get((from_id, ak))
                if ap is not None:
                    return Path(ap)
                op = self.objects.get((from_id, ak))
                if isinstance(op, (str, Path)):
                    return Path(op)
        return None

    def resolve_parsed_ref(
        self,
        step: StepSpec,
        in_key: str,
        ref: Any,
        *,
        prefer_objects: bool,
        expected_artifact: str | None = None,
        strict: bool = True,
    ) -> Any:
        known = {s.id for s in self.enabled_steps}
        parsed = parse_step_input_ref(ref, known_step_ids=known)
        if parsed is None:
            if strict:
                raise FlowError(
                    f"Step {step.id!r} ({step.kind}) input {in_key!r} is invalid: {ref!r}."
                )
            return None
        if parsed[0] == "path":
            return parsed[1]
        _, from_id, art = parsed
        art_key = str(art or "").strip()
        keys_to_try = (
            (art_key,)
            if art_key
            else ((expected_artifact,) if expected_artifact else _BARE_STEP_ARTIFACT_ORDER)
        )
        for cand in keys_to_try:
            val = self._lookup_step_value(from_id, cand, prefer_objects=prefer_objects)
            if (val) is not None:
                return val
        if strict:
            hint = (
                f" (artifact {art_key or expected_artifact!r})"
                if (art_key or expected_artifact)
                else ""
            )
            raise FlowError(
                (
                    f"Step {step.id!r} ({step.kind}) input {in_key!r} references unresolved "
                    f"step {from_id!r}{hint}."
                )
            )
        return None

    def _resolve_input_or_path(
        self, step: StepSpec, key: str, expected_artifact: str | None, *, prefer_objects: bool
    ) -> Any:
        if key in step.inputs:
            return self.resolve_parsed_ref(
                step,
                key,
                step.inputs[key],
                prefer_objects=prefer_objects,
                expected_artifact=expected_artifact,
            )
        if expected_artifact is not None:
            norm = expected_artifact.strip().lower().replace("-", "_")
            known = {s.id for s in self.enabled_steps}
            for in_k, ref_val in step.inputs.items():
                p = parse_step_input_ref(ref_val, known_step_ids=known)
                if (
                    p is not None
                    and p[0] == "step"
                    and str(p[2] or "").strip().lower().replace("-", "_") == norm
                ):
                    return self.resolve_parsed_ref(
                        step,
                        in_k,
                        ref_val,
                        prefer_objects=prefer_objects,
                        expected_artifact=expected_artifact,
                    )
        return None

    def resolve_input(self, step: StepSpec, key: str, expected_artifact: str | None = None) -> Any:
        return self._resolve_input_or_path(step, key, expected_artifact, prefer_objects=True)

    def resolve_artifact_path(
        self, step: StepSpec, key: str, expected_artifact: str | None = None
    ) -> Path | None:
        return self._resolve_input_or_path(step, key, expected_artifact, prefer_objects=False)

    def resolve_training_model_override(self, step: StepSpec) -> tuple[Path | str | None, bool]:
        known = {s.id for s in self.enabled_steps}
        explicit: list[tuple[str, Any]] = []
        for in_k, ref_v in step.inputs.items():
            k_n = str(in_k).strip().lower().replace("-", "_")
            p = parse_step_input_ref(ref_v, known_step_ids=known)
            art = (
                str(p[2] or "").strip().lower().replace("-", "_")
                if p is not None and p[0] == "step"
                else ""
            )
            if k_n in ("model", "merged") or art == "merged":
                explicit.append((in_k, ref_v))
        if len(explicit) > 1:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) declares multiple model inputs ("
                    f"{sorted(k for k, _ in explicit)}); provide at most one."
                ),
                code="unconsumed_step_input",
                facts={"step_id": step.id, "inputs": sorted(k for k, _ in explicit)},
            )
        if len(explicit) == 1:
            in_k, ref_v = explicit[0]
            return Path(
                self.resolve_parsed_ref(
                    step, in_k, ref_v, prefer_objects=False, expected_artifact="merged"
                )
            ), True
        cfg_m = step.config.get("model")
        rec_m = step.recipe.get("model") if isinstance(step.recipe, Mapping) else None
        if (isinstance(cfg_m, str) and cfg_m.strip()) or (isinstance(rec_m, str) and rec_m.strip()):
            return None, True
        return (
            (self.pipeline_ctx.latest_16bit_model_path, False)
            if self.pipeline_ctx.latest_16bit_model_path is not None
            else (None, False)
        )

    def resolve_step_dataset_input(
        self, step: StepSpec, prev_ids: set[str], *, allow_calibration: bool = False
    ) -> Path | None:
        data_keys = (
            frozenset({"dataset", "data", "calibration_data"})
            if allow_calibration
            else frozenset({"dataset", "data"})
        )
        data_arts = frozenset(
            {"acl_filtered_dataset", "company_brain_dataset", "synthesized_tasks"}
        )
        found: list[tuple[str, Any, str]] = []
        for in_k, ref_v in step.inputs.items():
            k_n = str(in_k).strip().lower().replace("-", "_")
            p = parse_step_input_ref(ref_v, known_step_ids=prev_ids)
            art = (
                str(p[2] or "").strip().lower().replace("-", "_")
                if p is not None and p[0] == "step"
                else ""
            )
            if k_n in data_keys or art in data_arts:
                found.append((in_k, ref_v, art))
        if len(found) > 1:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) declares multiple dataset inputs ("
                    f"{sorted(k for k, _, _ in found)}); provide at most one."
                ),
                code="unconsumed_step_input",
                facts={"step_id": step.id, "inputs": sorted(k for k, _, _ in found)},
            )
        if not found:
            return None
        in_k, ref_v, art = found[0]
        res = self.resolve_parsed_ref(
            step, in_k, ref_v, prefer_objects=False, expected_artifact=(art or None)
        )
        return Path(res) if res is not None else None

    def resolve_split_input(self, step: StepSpec) -> Any:
        matched = [
            k
            for k in step.inputs
            if str(k).strip().lower().replace("-", "_") in ("split", "qualified_split")
        ]
        if len(matched) > 1:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) declares multiple split inputs ("
                    f"{sorted(matched)})."
                ),
                code="unconsumed_step_input",
                facts={"step_id": step.id},
            )
        return self.resolve_input(step, matched[0] if matched else "split", "qualified_split")

    def resolve_patch_input(self, step: StepSpec) -> Any:
        matched = [
            k
            for k in step.inputs
            if str(k).strip().lower().replace("-", "_") in ("harness_patch", "patch")
        ]
        if len(matched) > 1:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) declares multiple patch inputs ("
                    f"{sorted(matched)})."
                ),
                code="unconsumed_step_input",
                facts={"step_id": step.id},
            )
        return self.resolve_input(step, matched[0] if matched else "harness_patch", "harness_patch")

    def assert_training_inputs_consumed(
        self, step: StepSpec, prev_ids: set[str], *, is_mlx_harness: bool = False
    ) -> None:
        if is_mlx_harness:
            allowed_k = {"model", "merged", "dataset", "data", "traces", "split", "qualified_split"}
            allowed_a = {
                "merged",
                "acl_filtered_dataset",
                "company_brain_dataset",
                "synthesized_tasks",
                "traces",
                "qualified_split",
            }
        elif step.kind == "abliterate":
            allowed_k = {"model", "merged", "adapter", "dataset", "data"}
            allowed_a = {"merged", "adapter", "acl_filtered_dataset", "company_brain_dataset"}
        else:
            allowed_k = {
                "model",
                "merged",
                "adapter",
                "dataset",
                "data",
                "traces",
                "split",
                "qualified_split",
                "harness_patch",
                "patch",
            }
            allowed_a = {
                "merged",
                "adapter",
                "acl_filtered_dataset",
                "company_brain_dataset",
                "synthesized_tasks",
                "traces",
                "qualified_split",
                "harness_patch",
            }
        for in_k, ref_v in step.inputs.items():
            p = parse_step_input_ref(ref_v, known_step_ids=prev_ids)
            if p is None:
                raise FlowError(
                    f"Step {step.id!r} ({step.kind}) has invalid input {in_k!r}: {ref_v!r}."
                )
            k_n = str(in_k).strip().lower().replace("-", "_")
            art = str(p[2] or "").strip().lower().replace("-", "_") if p[0] == "step" else ""
            if is_mlx_harness and (
                k_n in ("adapter", "harness_patch", "patch") or art in ("adapter", "harness_patch")
            ):
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} (harness_adapter, engine=mlx) does not consume "
                        f"input {in_k!r}: merge upstream adapters with `merge_base` and wire "
                        "`inputs.merged`, or run CUDA `harness_adapter`."
                    ),
                    code="unconsumed_step_input",
                    facts={"step_id": step.id, "input": in_k, "engine": "mlx"},
                )
            if k_n not in allowed_k and art not in allowed_a:
                raise ActuatorRefusal(
                    (
                        f"Step {step.id!r} ({step.kind}) declares unconsumed input key "
                        f"{in_k!r}; accepted keys are {sorted(allowed_k)}."
                    ),
                    code="unconsumed_step_input",
                    facts={"step_id": step.id, "input": in_k},
                )

    def resolve_16bit_model(self, step: StepSpec) -> tuple[str, bool, ArtifactRecord | None]:
        prev_ids = self.prev_step_ids()
        allow_data = step.kind in ("prune_moe", "quantize", "convert")
        resolved: tuple[str, bool, ArtifactRecord | None] | None = None
        for in_k, ref in step.inputs.items():
            p = parse_step_input_ref(ref, known_step_ids=prev_ids)
            if p is None:
                raise FlowError(
                    f"Step {step.id!r} ({step.kind}) input {in_k!r} is invalid: {ref!r}."
                )
            k_n = str(in_k).strip().lower().replace("-", "_")
            if allow_data and k_n in ("calibration_data", "dataset", "data"):
                continue
            if p[0] == "step":
                _, from_id, ref_art = p
                norm = ref_art.lower().replace("-", "_") if ref_art else ""
                if k_n not in ("model", "merged", "source", "input") and norm != "merged":
                    raise ActuatorRefusal(
                        f"Step {step.id!r} ({step.kind}) declares unconsumed input key {in_k!r}.",
                        code="unconsumed_step_input",
                        facts={"step_id": step.id, "input": in_k},
                    )
                if resolved is not None:
                    raise ActuatorRefusal(
                        f"Step {step.id!r} ({step.kind}) accepts only one 16-bit model input.",
                        code="unconsumed_step_input",
                        facts={"step_id": step.id},
                    )
                if norm in ("adapter", "lora_gguf") or (
                    not norm
                    and (
                        (from_id, "adapter") in self.artifacts
                        or (from_id, "lora_gguf") in self.artifacts
                    )
                    and (from_id, "merged") not in self.artifacts
                ):
                    raise ActuatorRefusal(
                        (
                            f"Step {step.id!r} ({step.kind}) requires 16-bit weights, not "
                            f"unmerged adapter from {from_id!r}. Insert `merge_base` first."
                        ),
                        code="unmerged_adapter_before_stage45",
                    )
                art_p = (
                    self.artifacts.get((from_id, ref_art))
                    if ref_art
                    else self.artifacts.get((from_id, "merged"))
                )
                if (art_p) is None:
                    raise FlowError(
                        (
                            f"Step {step.id!r} ({step.kind}) input {in_k!r} references "
                            f"unresolved 16-bit artifact from {from_id!r}."
                        )
                    )
                resolved = (
                    str(art_p),
                    False,
                    self.pipeline_ctx.lookup_artifact(
                        step_id=from_id, kind=(ref_art or "merged"), path=art_p
                    ),
                )
            else:
                if k_n not in ("model", "merged", "source", "input"):
                    raise ActuatorRefusal(
                        (
                            f"Step {step.id!r} ({step.kind}) declares unconsumed literal "
                            f"input key {in_k!r}."
                        ),
                        code="unconsumed_step_input",
                        facts={"step_id": step.id, "input": in_k},
                    )
                if resolved is not None:
                    raise ActuatorRefusal(
                        f"Step {step.id!r} ({step.kind}) accepts only one 16-bit model input.",
                        code="unconsumed_step_input",
                        facts={"step_id": step.id},
                    )
                resolved = (str(p[1]), True, None)
        if resolved is not None:
            return resolved
        if step.config.get("model"):
            return str(step.config["model"]), True, None
        if self.pipeline_ctx.latest_active_kind == "adapter":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}) requires 16-bit HF weights, but the "
                    "latest upstream artifact is an unmerged LoRA adapter. Insert "
                    "`merge_base` first."
                ),
                code="unmerged_adapter_before_stage45",
            )
        if self.pipeline_ctx.latest_16bit_model_path is not None:
            return (
                str(self.pipeline_ctx.latest_16bit_model_path),
                False,
                self.pipeline_ctx.lookup_artifact(path=self.pipeline_ctx.latest_16bit_model_path),
            )
        if self.pipeline.model:
            return str(self.pipeline.model), False, None
        raise FlowError(f"Step {step.id!r} ({step.kind}) has no 16-bit model input.")

    def llm_url_for(self, step: StepSpec) -> str:
        if self.managed_vllm_base is not None:
            return f"{self.managed_vllm_base}/v1"
        return (
            self.llm_url
            or str(step.config.get("llm_url") or "")
            or os.environ.get("ACTUATOR_LLM_URL")
            or "http://127.0.0.1:8000/v1"
        )

    def containers_at_once(self, step: StepSpec, task_dirs: Sequence[Path]) -> int:
        raw = step.config.get("max_concurrent_containers")
        if raw is not None:
            return int(raw)
        url = self.llm_url_for(step)
        if url not in self.served_by_vllm:
            entries = _served_models(url) or []
            self.served_by_vllm[url] = any(str(e.get("owned_by") or "") == "vllm" for e in entries)
        if not self.served_by_vllm[url] or not task_dirs:
            return 1
        from actuator.harness.hygiene import default_max_concurrent_containers

        return default_max_concurrent_containers(list(task_dirs))

    def runner_for(self, step: StepSpec, step_dir: Path, task_dirs: Sequence[Path] = ()) -> Any:
        if self.rollout_runner is not None:
            return self.rollout_runner
        from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge

        conc = self.containers_at_once(step, task_dirs)
        self.rollout_concurrency[step.id] = conc
        kw: dict[str, Any] = {
            "run_id": _bridge_run_id(self.pipeline.run.id, step.id),
            "trace_dir": step_dir / "traces",
            "max_concurrent_containers": conc,
        }
        if step.config.get("max_output_tokens") is not None:
            kw["max_output_tokens"] = int(step.config["max_output_tokens"])
        bridge = HarborOpenEnvBridge(**kw)
        self.bridges_used.append(bridge)
        return bridge

    def adapter_inputs_reasoning(self, step: StepSpec) -> dict[str, Any] | None:
        from actuator.eval.harness_verdict import read_trained_reasoning
        from actuator.harness.contracts import combine_reasoning

        found = []
        known = {s.id for s in self.enabled_steps}
        for key, ref in step.inputs.items():
            p = parse_step_input_ref(ref, known_step_ids=known)
            if p is not None and p[0] == "step":
                if p[2] == "adapter" or (not p[2] and key.startswith("adapter")):
                    found.append(self.trained_reasoning_by_step.get(p[1]))
            elif key.startswith("adapter"):
                found.append(read_trained_reasoning(ref))
        if not found and step.config.get("adapters"):
            found = [read_trained_reasoning(str(a)) for a in step.config["adapters"]]
        return combine_reasoning(found) if found else None

    def harness_targets_for(
        self, step: StepSpec, dataset_spec: str, *, reasoning_effort: str | None = None
    ) -> list[Any]:
        from actuator.harness.contracts import HarnessTarget

        raw_h = step.config.get("harnesses")
        names = (
            list(dict.fromkeys(str(h).strip() for h in raw_h if str(h).strip()))
            if (isinstance(raw_h, Sequence) and not isinstance(raw_h, (str, bytes)) and raw_h)
            else [str(step.config.get("harness") or self.pipeline.harness or "pi").strip()]
        )
        sb_raw = str(step.config.get("sandbox") or "docker")
        sb: Any = sb_raw if sb_raw in ("docker", "podman", "apple-container") else "docker"
        self.harnesses_used.update(names)
        return [
            HarnessTarget(
                name=h,
                dataset=dataset_spec,
                sandbox=sb,
                model=str(step.config.get("model") or self.pipeline.model or ""),
                reasoning_effort=reasoning_effort,
                agent_timeout_sec=float(
                    step.config.get("agent_timeout_sec", step.config.get("timeout_sec", 600.0))
                ),
                agent_step_limit=int(step.config.get("agent_step_limit", 30)),
                acl_scope=self.pipeline.effective_acl_scope(step),
                version=self.pipeline.harness_versions.get(h),
            )
            for h in names
        ]
