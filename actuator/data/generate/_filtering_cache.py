"""Manifest validation, cache fingerprinting, and judge/model resolution for prompt filtering."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.jsonl import iter_jsonl_lines
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

_REQUIRED_FILTER_MANIFEST_KEYS = (
    "model",
    "model_source",
    "revision",
    "samples",
    "temperature",
    "top_p",
    "max_new_tokens",
    "enable_thinking",
    "reasoning_effort",
    "seed",
    "dataset_fingerprint",
)


def _validate_pass_band(
    min_pass: float | None, max_pass: float | None, pass_threshold: float
) -> None:
    if (
        isinstance(pass_threshold, bool)
        or not isinstance(pass_threshold, (int, float))
        or not math.isfinite(pass_threshold)
    ):
        raise DataRefusal(f"pass_threshold must be a finite number, not {pass_threshold!r}")
    for flag, val in (("--min-pass", min_pass), ("--max-pass", max_pass)):
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise DataRefusal(f"{flag} must be a finite number between 0.0 and 1.0, not {val!r}")
        if not (0.0 <= val <= 1.0):
            raise DataRefusal(f"{flag} {val} is out of range; expected a value between 0.0 and 1.0")
    if min_pass is not None and max_pass is not None and min_pass > max_pass:
        raise DataRefusal(
            (
                f"--min-pass ({min_pass}) must not exceed --max-pass ({max_pass}); both "
                "bounds must satisfy 0.0 <= min_pass <= max_pass <= 1.0"
            )
        )
    if min_pass == 1.0 and max_pass is None:
        raise DataRefusal(
            (
                "--min-pass 1.0 leaves no prompts under the default upper bound (< 1.0); "
                "pass --max-pass 1.0 explicitly to include always-solved prompts"
            )
        )
    if max_pass == 0.0 and min_pass is None:
        raise DataRefusal(
            (
                "--max-pass 0.0 leaves no prompts under the default lower bound (> 0.0); "
                "pass --min-pass 0.0 explicitly to include never-solved prompts"
            )
        )


def _filter_row_identities(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str], str]:
    raw_ids = [str(r.get("prompt_id") or r.get("id") or "").strip() for r in rows]
    use_raw = bool(raw_ids) and all(raw_ids) and len(set(raw_ids)) == len(raw_ids)
    prompt_ids = raw_ids if use_raw else [f"row_{i:05d}" for i in range(len(rows))]
    prompt_hashes = [
        hashlib.sha256(
            json.dumps(r.get("prompt"), sort_keys=True, ensure_ascii=False, default=str).encode(
                "utf-8"
            )
        ).hexdigest()
        for r in rows
    ]
    fp = hashlib.sha256(
        json.dumps(list(zip(prompt_ids, prompt_hashes, strict=True)), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()
    return prompt_ids, prompt_hashes, fp


def _validate_filter_manifest_complete(manifest: Mapping[str, Any], manifest_path: Path) -> None:
    missing = [k for k in _REQUIRED_FILTER_MANIFEST_KEYS if k not in manifest]
    if missing:
        raise DataRefusal(
            (
                f"{manifest_path}: incomplete staging manifest (missing {', '.join(missing)}"
                "). Remove stale cache files or use a fresh --work-dir."
            )
        )
    for k in ("model", "model_source", "dataset_fingerprint"):
        if not isinstance(manifest.get(k), str) or not str(manifest[k]).strip():
            raise DataRefusal(
                (
                    f"{manifest_path}: invalid or empty {k!r} in staging manifest. Use a "
                    "fresh --work-dir."
                )
            )
    for k in ("samples", "max_new_tokens", "seed"):
        v = manifest.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            raise DataRefusal(
                f"{manifest_path}: invalid {k!r}={v!r} in staging manifest. Use a fresh --work-dir."
            )
    for k in ("temperature", "top_p"):
        v = manifest.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise DataRefusal(
                f"{manifest_path}: invalid {k!r}={v!r} in staging manifest. Use a fresh --work-dir."
            )


def _load_filter_jsonl_cache(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out, False
    raw = path.read_bytes()
    if not raw:
        return out, False
    needs_repair = False
    trailing = b""
    if raw.endswith(b"\n"):
        complete = raw
    else:
        last_nl = raw.rfind(b"\n")
        complete, trailing = (
            (raw[: last_nl + 1], raw[last_nl + 1 :]) if last_nl != -1 else (b"", raw)
        )
    try:
        text = complete.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataRefusal(f"{path}: invalid UTF-8 in completed staging records: {exc}") from exc
    for pos, line in enumerate(iter_jsonl_lines(text)):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DataRefusal(f"{path}: corrupted staging record at line {pos + 1}: {exc}") from exc
        if isinstance(obj, dict):
            pid = str(obj.get("prompt_id") or "").strip()
            if pid:
                out[pid] = obj
    if not raw.endswith(b"\n"):
        preserved: dict[str, Any] | None = None
        if trailing.strip():
            try:
                parsed = json.loads(trailing.decode("utf-8").strip())
                if isinstance(parsed, dict):
                    preserved = parsed
            except (UnicodeDecodeError, ValueError):
                preserved = None
        if preserved is not None:
            pid = str(preserved.get("prompt_id") or "").strip()
            if pid:
                out[pid] = preserved
            with path.open("ab") as fh:
                fh.write(b"\n")
        else:
            needs_repair = True
    return out, needs_repair


def _split_model_revision(spec: str) -> tuple[str, str | None]:
    from actuator.recipes.schema import hub_source

    try:
        return hub_source(spec)
    except ActuatorRefusal as exc:
        raise DataRefusal(str(exc)) from exc


def _reward_spec_fingerprint(reward_spec: str | None) -> dict[str, Any] | None:
    if not reward_spec:
        return None
    from actuator.probes.reward import _entries, _file_entry

    try:
        entries = _entries(reward_spec)
    except ValueError:
        return {"spec": reward_spec, "entries": []}
    fps: list[dict[str, Any]] = []
    for entry, weight in entries:
        found = _file_entry(entry)
        if found:
            resolved = found[0].expanduser().resolve()
            try:
                file_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
            except OSError:
                file_sha = None
            fps.append(
                {
                    "entry": entry,
                    "weight": weight,
                    "file": str(resolved),
                    "function": found[1],
                    "file_sha256": file_sha,
                }
            )
        else:
            fps.append({"entry": entry, "weight": weight})
    return {"spec": reward_spec, "entries": fps}


def _callable_cache_identity(fn: Any) -> tuple[str | None, bool]:
    if fn is None:
        return "", True
    if not inspect.isfunction(fn):
        return None, False
    name = getattr(fn, "__name__", "")
    qname = getattr(fn, "__qualname__", "")
    if (
        name == "<lambda>"
        or "<lambda>" in qname
        or "<locals>" in qname
        or getattr(fn, "__closure__", None)
    ):
        return None, False
    try:
        src_file = inspect.getsourcefile(fn)
    except (TypeError, OSError):
        src_file = None
    if not src_file:
        return None, False
    src_path = Path(src_file)
    if not src_path.is_file():
        return None, False
    try:
        src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    except OSError:
        return None, False
    return f"func:{getattr(fn, '__module__', '')}.{qname}@{src_sha}", True


def _extract_judge_cache_config(
    answer_judge: Any, judge_reasoning_effort: str | None = None
) -> tuple[dict[str, Any] | None, bool]:
    if answer_judge is None:
        return None, True
    j_cfg = getattr(answer_judge, "config", None)
    j_model = getattr(answer_judge, "model_name", None)
    if j_cfg is not None and j_model is not None:
        comp_id, comp_ok = _callable_cache_identity(getattr(answer_judge, "complete_fn", None))
        if not comp_ok:
            return None, False
        cfg_dict: dict[str, Any] = {
            "provider": str(getattr(j_cfg, "provider_kind", "") or ""),
            "cli_id": getattr(j_cfg, "cli_id", None),
            "model": str(j_model or getattr(j_cfg, "model", "") or ""),
            "api_base": str(getattr(j_cfg, "base_url", "") or ""),
            "reasoning_effort": judge_reasoning_effort
            if judge_reasoning_effort is not None
            else getattr(j_cfg, "reasoning_effort", None),
            "mask_pii": bool(getattr(j_cfg, "mask_pii", False)),
            "timeout": float(getattr(j_cfg, "timeout", 0.0) or 0.0),
            "max_tokens": int(getattr(j_cfg, "max_tokens", 0) or 0),
            "temperature": float(getattr(j_cfg, "temperature", 0.0) or 0.0),
            "raw_spec": str(getattr(j_cfg, "raw_spec", "") or ""),
            **({"complete_fn": comp_id} if comp_id else {}),
        }
        return cfg_dict, True
    j_id, j_ok = _callable_cache_identity(answer_judge)
    return ({"callable": j_id}, True) if j_ok else (None, False)


def _filter_grade_cache_key(
    *,
    prompt_sha256: str,
    completions: Sequence[str],
    finish_reasons: Sequence[str | None],
    row: Mapping[str, Any],
    grade_cfg: Mapping[str, Any],
) -> str | None:
    """Bind a cached grade record to prompt, completions, references, verifiers, and judge config."""
    scorer = grade_cfg.get("scorer")
    scorer_key = str(grade_cfg.get("scorer_key") or "")
    if scorer is not None:
        s_id, s_ok = _callable_cache_identity(scorer)
        if not s_ok:
            return None
        scorer_key = s_id or scorer_key

    answer_judge = grade_cfg.get("answer_judge")
    judge_effort = grade_cfg.get("judge_reasoning_effort")
    eff_judge_cfg: dict[str, Any] = {}
    if answer_judge is not None:
        extracted, j_ok = _extract_judge_cache_config(answer_judge, judge_effort)
        if not j_ok:
            return None
        eff_judge_cfg.update(extracted or {})
    raw_jcfg = grade_cfg.get("judge_config")
    if isinstance(raw_jcfg, Mapping):
        eff_judge_cfg.update({str(k): v for k, v in raw_jcfg.items() if k != "api_key"})

    payload = {
        "prompt_sha256": prompt_sha256,
        "completions": list(completions),
        "finish_reasons": list(finish_reasons),
        "reference": {k: v for k, v in row.items() if k != "prompt"},
        "reward": _reward_spec_fingerprint(grade_cfg.get("reward_spec")),
        "env": grade_cfg.get("env_spec"),
        "answer_judge": str(grade_cfg.get("answer_judge_key") or ""),
        "judge_config": eff_judge_cfg or None,
        "judge_reasoning_effort": judge_effort,
        "scorer": scorer_key,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _normalize_custom_generator_output(
    raw_groups: Sequence[Sequence[Any]], n_prompts: int, samples: int
) -> tuple[list[list[str]], list[list[str | None]]]:
    if len(raw_groups) != n_prompts or any(len(g) != samples for g in raw_groups):
        raise DataRefusal(f"custom generator must return {n_prompts} groups of {samples} answers")
    texts = []
    reasons = []
    for grp in raw_groups:
        texts.append(
            [str(it.get("text") or "") if isinstance(it, Mapping) else str(it) for it in grp]
        )
        reasons.append(
            [
                str(it["finish_reason"])
                if (isinstance(it, Mapping) and it.get("finish_reason") is not None)
                else None
                for it in grp
            ]
        )
    return texts, reasons


def _resolve_filter_model_and_judge(
    stage_norm: str,
    model: str | None,
    existing_manifest: Mapping[str, Any] | None,
    work_path: Path | None,
    manifest_path: Path | None,
    opts: Mapping[str, Any],
) -> tuple[str, str, str | None, Any, str, str | None]:
    supplied = model.strip() if isinstance(model, str) and model.strip() else ""
    if stage_norm == "grade":
        if existing_manifest is None:
            raise DataRefusal(
                (
                    f"{manifest_path}: missing generation manifest required for --stage "
                    f"grade. Run `actuator data filter --stage generate --work-dir {work_path}"
                    " ...` first."
                )
            )
        m_model = str(existing_manifest.get("model") or "").strip()
        if not m_model:
            raise DataRefusal(
                (
                    f"{manifest_path}: generation manifest has no recorded policy model; "
                    "cannot validate judge safety or grade cached rollouts."
                )
            )
        m_src, m_rev = _split_model_revision(m_model)
        if existing_manifest.get("model_source"):
            m_src = str(existing_manifest["model_source"])
        if "revision" in existing_manifest:
            m_rev = existing_manifest.get("revision")
        if supplied and _split_model_revision(supplied) != (m_src, m_rev):
            raise DataRefusal(
                (
                    f"{work_path}: --model {supplied!r} disagrees with the generation "
                    f"manifest policy {m_model!r}. Drop --model or use a fresh --work-dir."
                )
            )
        eff_model = m_model
        model_src = m_src
        model_rev = m_rev
    else:
        eff_model = supplied or (
            str(existing_manifest.get("model") or "").strip()
            if existing_manifest is not None
            else ""
        )
        if not eff_model:
            raise DataRefusal(f"--stage {stage_norm} requires --model MODEL")
        model_src, model_rev = _split_model_revision(eff_model)

    j_effort = (
        str(opts["judge_reasoning_effort"]).strip()
        if opts["judge_reasoning_effort"] and str(opts["judge_reasoning_effort"]).strip()
        else None
    )
    resolved_judge: Any = None
    judge_key = ""
    raw_judge = opts["answer_judge"]
    if raw_judge is not None:
        if isinstance(raw_judge, str):
            spec_str = raw_judge.strip()
            if spec_str:
                from actuator.probes.verifiers.answer_judge import connect_answer_judge

                resolved_judge = connect_answer_judge(
                    spec_str,
                    policy_model=eff_model,
                    judge_params_b=opts["judge_params_b"],
                    policy_params_b=opts["policy_params_b"],
                    reasoning_effort=j_effort,
                )
                judge_key = (
                    f"{resolved_judge.model_name}@"
                    f"{resolved_judge.config.base_url or resolved_judge.config.provider_kind}"
                )
        else:
            j_model = getattr(raw_judge, "model_name", None)
            if j_model:
                from actuator.eval.providers import validate_judge_against_policy

                validate_judge_against_policy(
                    str(j_model),
                    eff_model,
                    judge_params_b=opts["judge_params_b"],
                    policy_params_b=opts["policy_params_b"],
                    allow_smaller_judge=bool(getattr(raw_judge, "allow_smaller_judge", False)),
                    context="data filter answer judging",
                )
                j_cfg = getattr(raw_judge, "config", None)
                j_ep = getattr(j_cfg, "base_url", "") or getattr(j_cfg, "provider_kind", "")
                judge_key = f"{j_model}@{j_ep}" if j_ep else str(j_model)
            else:
                judge_key = (
                    f"{getattr(raw_judge, '__module__', '')}."
                    f"{getattr(raw_judge, '__qualname__', getattr(raw_judge, '__name__', type(raw_judge).__name__))}"
                )
            resolved_judge = raw_judge
    if j_effort is None and resolved_judge is not None:
        cfg_eff = getattr(getattr(resolved_judge, "config", None), "reasoning_effort", None)
        if cfg_eff is not None and str(cfg_eff).strip():
            j_effort = str(cfg_eff).strip()
    return eff_model, model_src, model_rev, resolved_judge, judge_key, j_effort


def _check_manifest_match(
    existing_manifest: Mapping[str, Any] | None,
    work_path: Path | None,
    manifest_path: Path | None,
    stage_norm: str,
    expected: Mapping[str, Any],
) -> None:
    if work_path is not None and stage_norm in ("all", "generate") and existing_manifest is None:
        orphans = [
            p.name
            for p in (work_path / "raw_rollouts.jsonl", work_path / "generations.jsonl")
            if p.is_file() and p.stat().st_size > 0
        ]
        if orphans:
            raise DataRefusal(
                f"{work_path}: found existing cached rollout file(s) ({', '.join(orphans)}) without "
                f"{manifest_path.name if manifest_path else 'filter_manifest.json'}. Refusing to attribute orphan "
                f"cached rollouts to policy {expected['model']!r}; remove the stale files or use a fresh --work-dir."
            )
    if existing_manifest is None:
        return
    if str(existing_manifest["dataset_fingerprint"]) != expected["dataset_fingerprint"]:
        raise DataRefusal(
            (
                f"{work_path}: staging manifest matches a different dataset (expected "
                f"fingerprint {str(existing_manifest['dataset_fingerprint'])[:12]}, got "
                f"{expected['dataset_fingerprint'][:12]}). Use a fresh --work-dir for a new "
                "dataset."
            )
        )
    if int(existing_manifest["samples"]) != expected["samples"]:
        raise DataRefusal(
            (
                f"{work_path}: staging manifest recorded samples="
                f"{existing_manifest['samples']}, but --samples={expected['samples']} was "
                "requested. Match --samples or use a new --work-dir."
            )
        )
    if stage_norm in ("all", "generate"):
        mismatches: list[str] = []
        if (str(existing_manifest["model_source"]), existing_manifest["revision"]) != (
            expected["model_source"],
            expected["revision"],
        ):
            mismatches.append(
                (
                    f"model/revision (manifest={existing_manifest['model']!r}, requested="
                    f"{expected['model']!r})"
                )
            )
        for k in (
            "max_new_tokens",
            "enable_thinking",
            "reasoning_effort",
            "temperature",
            "top_p",
            "seed",
        ):
            if existing_manifest[k] != expected[k]:
                mismatches.append(
                    f"{k} (manifest={existing_manifest[k]!r}, requested={expected[k]!r})"
                )
        if mismatches:
            raise DataRefusal(
                (
                    f"{work_path}: staging manifest generation provenance mismatch: "
                    f"{'; '.join(mismatches)}. Match the original generation settings or use "
                    "a fresh --work-dir."
                )
            )
