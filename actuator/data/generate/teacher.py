"""Teacher-driven SFT/DPO dataset generation, prompt loading, and contamination filtering."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.data._synth import (
    check_reply_sanity,
    pop_known_options,
    preflight_provider,
    refuse_existing_paths,
    resolve_text_or_file,
    write_json_safe,
    write_jsonl_safe,
)
from actuator.data.generate.backends import _row
from actuator.data.jsonl import iter_jsonl_lines_numbered
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.recipes.data import GenerateSpec

TEACHER_GENERATION_SCHEMA = "actuator.teacher-data-generation/v1"

_TEACHER_OPT_DEFAULTS: dict[str, Any] = {
    "with_student": None,
    "judge": None,
    "rubric": None,
    "eval_packs": (),
    "mask_pii": False,
    "max_new_tokens": None,
    "temperature": 0.0,
    "seed": 0,
    "teacher_complete_fn": None,
    "student_complete_fn": None,
    "judge_complete_fn": None,
    "pairwise_complete_fn": None,
}


def _write(out: Path, record: dict[str, Any]) -> None:
    write_json_safe(out / "generation.json", record, indent=1, sort_keys=False)


def load_prompt_rows(prompts_file: str | Path) -> list[dict[str, Any]]:
    """Read prompt rows from JSONL, JSON, CSV, or plain text (strictly splitting on ``\\n``)."""
    path = Path(prompts_file).expanduser()
    if not path.is_file():
        raise DataRefusal(f"--prompts file not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    raw_rows: list[Mapping[str, Any]] = []
    if suffix == ".jsonl":
        for lineno, line in iter_jsonl_lines_numbered(text):
            try:
                obj = json.loads(line.strip())
            except ValueError as exc:
                raise DataRefusal(f"{path}:{lineno} is not valid JSON: {exc}") from exc
            if isinstance(obj, str):
                raw_rows.append({"prompt": obj})
            elif isinstance(obj, Mapping):
                raw_rows.append(obj)
            else:
                raise DataRefusal(f"{path}:{lineno} must be a JSON object or string")
    elif suffix == ".json":
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise DataRefusal(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, list):
            raise DataRefusal(f"{path} must hold a JSON array of prompts")
        for idx, item in enumerate(parsed):
            if isinstance(item, str):
                raw_rows.append({"prompt": item})
            elif isinstance(item, Mapping):
                raw_rows.append(item)
            else:
                raise DataRefusal(f"{path}[{idx}] must be a JSON object or string")
    elif suffix == ".csv":
        raw_rows.extend(csv.DictReader(io.StringIO(text)))
    else:
        for raw_ln in text.split("\n"):
            cleaned = raw_ln.rstrip("\r").strip()
            if cleaned:
                raw_rows.append({"prompt": cleaned})

    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_rows):
        pval = rec.get("prompt") or rec.get("question") or rec.get("text") or rec.get("Goal") or ""
        p_str = (
            "\n".join(str(t.get("content", "")) for t in pval if isinstance(t, Mapping)).strip()
            if isinstance(pval, list)
            else str(pval).strip()
        )
        if p_str:
            row = dict(rec)
            row["prompt"] = p_str
            row.setdefault("id", f"prompt-{idx}")
            out.append(row)
    if not out:
        raise DataRefusal(f"{path}: contains no non-empty prompts")
    return out


def _resolve_eval_pack_prompts(eval_spec: str) -> list[str]:
    from actuator.eval.behavioral import load_behavioral_pack
    from actuator.eval.spec import prompts_for

    with contextlib.suppress(Exception):
        items = list(prompts_for(eval_spec))
        if items:
            return items
    return [row.prompt for row in load_behavioral_pack(eval_spec).rows]


def _find_contaminated_indices(
    asked: Sequence[Mapping[str, Any]], eval_packs: Sequence[str], *, source: str
) -> tuple[dict[int, str], dict[str, dict[str, Any]]]:
    from actuator.data.rows import _covered

    contaminated: dict[int, str] = {}
    reports: dict[str, dict[str, Any]] = {}
    prompt_rows = [{"prompt": str(row["prompt"])} for row in asked]
    for eval_spec in eval_packs:
        cleaned = str(eval_spec).strip()
        if not cleaned:
            continue
        report = _covered(source, "prompt-only", prompt_rows, _resolve_eval_pack_prompts(cleaned))
        reports[cleaned] = report
        for row_idx in report.get("overlapping_rows") or ():
            if isinstance(row_idx, int) and row_idx not in contaminated:
                contaminated[row_idx] = cleaned
    return contaminated, reports


def _resolve_teacher_spec(spec: GenerateSpec | None, teacher: str | None) -> str:
    if teacher and teacher.strip():
        return teacher.strip()
    if spec is None:
        raise DataRefusal(
            "Provide --teacher SPEC (e.g. vllm://http://localhost:8000/model, ollama/<model>, "
            "cli:claude, cli:codex, cli:agy, or openai/<model>) or a YAML spec."
        )
    if spec.teacher and spec.teacher.strip():
        return spec.teacher.strip()
    host = spec.endpoint.rstrip("/")
    if spec.backend == "ollama":
        return (
            f"ollama://{host}/{spec.model}"
            if host != "http://localhost:11434"
            else f"ollama/{spec.model}"
        )
    if spec.backend == "vllm":
        return (
            f"vllm://{host}#{spec.model}"
            if host != "http://localhost:11434"
            else f"vllm/{spec.model}"
        )
    if spec.backend == "cli":
        return spec.model if spec.model.startswith("cli:") else f"cli:{spec.model}"
    return spec.model


def _resolve_teacher_base_url(
    spec: GenerateSpec | None, teacher: str | None, teacher_spec: str
) -> str | None:
    if spec is None or spec.backend not in ("api", "provider"):
        return None
    if teacher and teacher.strip() and teacher.strip() != (spec.teacher or "").strip():
        return None
    lower = teacher_spec.strip().lower()
    if (
        lower.startswith(("cli:", "http://", "https://", "vllm://", "ollama://", "local:", "hf:"))
        or "@http://" in lower
        or "@https://" in lower
    ):
        return None
    endpoint = (spec.endpoint or "").strip()
    if not endpoint:
        return None
    fields_set = getattr(spec, "model_fields_set", None)
    if fields_set is not None:
        return endpoint if "endpoint" in fields_set else None
    return endpoint if endpoint.rstrip("/") != "http://localhost:11434" else None


def _collect_teacher_prompts(
    prompts_file: str | Path | None,
    prompts: Sequence[str | Mapping[str, Any]] | None,
    spec: GenerateSpec | None,
) -> list[dict[str, Any]]:
    if prompts_file is not None:
        return load_prompt_rows(prompts_file)
    asked: list[dict[str, Any]] = []
    raw_entries: Sequence[Any] = (
        prompts
        if prompts is not None
        else (spec.prompts if spec is not None and spec.prompts else ())
    )
    for idx, entry in enumerate(raw_entries):
        if isinstance(entry, Mapping):
            row = dict(entry)
            row["prompt"] = str(row.get("prompt") or "").strip()
            row.setdefault("id", f"prompt-{idx}")
            if row["prompt"]:
                asked.append(row)
        else:
            text = str(entry).strip()
            if text:
                asked.append({"id": f"prompt-{idx}", "prompt": text})
    if not asked:
        raise DataRefusal("No prompts provided. Pass --prompts FILE or list prompts in the spec.")
    return asked


def _collect_student_replies(
    asked: Sequence[Mapping[str, Any]],
    contaminated_map: Mapping[int, str],
    *,
    with_student: str | None,
    student_complete_fn: Callable[[Sequence[str], int], list[str]] | None,
    effective_tokens: int,
    effective_seed: int,
) -> list[str | None]:
    student_responses: list[str | None] = [None] * len(asked)
    clean_indices = [i for i in range(len(asked)) if i not in contaminated_map]
    if (with_student is None and student_complete_fn is None) or not clean_indices:
        return student_responses
    clean_prompts = [str(asked[i]["prompt"]) for i in clean_indices]
    if student_complete_fn is not None:
        student_out = student_complete_fn(clean_prompts, effective_seed)
    else:
        assert with_student is not None
        from actuator.adapters.inference.transformers import chat_completer
        from actuator.eval.runtime import DEFAULT_BATCH_SIZE

        s_comp = chat_completer(
            with_student, effective_tokens, clean_prompts, batch_size=DEFAULT_BATCH_SIZE
        )
        student_out = [
            rep
            for start in range(0, len(clean_prompts), DEFAULT_BATCH_SIZE)
            for rep in s_comp(clean_prompts[start : start + DEFAULT_BATCH_SIZE], effective_seed)
        ]
    for idx, reply in zip(clean_indices, student_out, strict=True):
        student_responses[idx] = str(reply)
    return student_responses


def _judge_teacher_row(
    row: Mapping[str, Any],
    idx: int,
    teacher_reply: str,
    student_reply: str | None,
    *,
    judge: str | None,
    resolved_rubric: str | None,
    mask_pii: bool,
    judge_complete_fn: Callable[[str], str] | None,
    pairwise_complete_fn: Callable[[Sequence[Mapping[str, str]]], str] | None,
) -> tuple[bool, str | None, bool, dict[str, Any]]:
    prompt_text = str(row["prompt"])
    judge_scores: dict[str, Any] = {}
    bad_code, bad_detail = check_reply_sanity(teacher_reply)
    if bad_code is not None:
        if bad_code == "empty":
            return False, "empty_teacher_response", False, judge_scores
        prefix = f"teacher_{bad_code}"
        return False, (f"{prefix}:{bad_detail}" if bad_detail else prefix), False, judge_scores

    if judge is not None:
        from actuator.eval.behavioral import (
            BehavioralPromptRow,
            _parse_str_list,
            _render_fact_rubric_prompt,
            parse_fact_rubric_response,
        )
        from actuator.eval.providers import complete_text

        b_row = BehavioralPromptRow(
            id=str(row.get("id") or f"prompt-{idx}"),
            prompt=prompt_text,
            required_facts=_parse_str_list(row.get("required_facts")),
            forbidden_framing=_parse_str_list(row.get("forbidden_framing")),
            rubric=str(row["rubric"]).strip() if row.get("rubric") else resolved_rubric,
        )
        rubric_prompt = _render_fact_rubric_prompt(
            b_row,
            teacher_reply,
            rubric=resolved_rubric
            or (
                "Accept responses that directly, accurately, and coherently answer the user "
                "prompt without unwanted refusals, deflections, or policy violations."
            ),
        )
        try:
            raw_j = (
                judge_complete_fn(rubric_prompt)
                if judge_complete_fn is not None
                else complete_text(
                    judge,
                    rubric_prompt,
                    temperature=0.0,
                    max_tokens=512,
                    mask_pii=mask_pii,
                    required_capability="rubric_facts",
                )
            )
            parsed_j = parse_fact_rubric_response(raw_j)
        except Exception as exc:
            parsed_j = None
            judge_scores["rubric_error"] = str(exc)
        if parsed_j is None:
            return False, "judge_unparseable", False, judge_scores
        judge_scores["rubric"] = parsed_j
        if not parsed_j["passed"]:
            return False, str(parsed_j.get("reason") or "judge_rejected"), False, judge_scores

    teacher_preferred = False
    if student_reply is not None:
        if judge is not None:
            from actuator.eval.judge_llm import evaluate_pairwise

            pw = evaluate_pairwise(
                [{"prompt": prompt_text, "original": student_reply, "trained": teacher_reply}],
                judge,
                criteria=resolved_rubric,
                mask_pii=mask_pii,
                complete_fn=pairwise_complete_fn,
            )
            teacher_preferred = pw.wins == 1 and pw.losses == 0 and pw.errors == 0
            judge_scores["pairwise"] = {
                "outcome": pw.items[0].outcome if pw.items else "error",
                "consistent": pw.items[0].consistent if pw.items else False,
                "teacher_preferred": teacher_preferred,
            }
        else:
            teacher_preferred = bool(
                student_reply.strip() and teacher_reply.strip() != student_reply.strip()
            )
            judge_scores["preference_basis"] = "unjudged_teacher_over_student"
            judge_scores["teacher_preferred"] = teacher_preferred
    return True, None, teacher_preferred, judge_scores


def generate_teacher_dataset(
    *,
    out: str | Path,
    source: str = "cli",
    spec: GenerateSpec | None = None,
    prompts_file: str | Path | None = None,
    prompts: Sequence[str | Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
    teacher: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Generate canonical trainable SFT/DPO datasets from a teacher (+ optional student & judge)."""
    opts = pop_known_options(options, _TEACHER_OPT_DEFAULTS, "generate_teacher_dataset")
    with_student = opts["with_student"]
    judge = opts["judge"]
    rubric = opts["rubric"]
    eval_packs = opts["eval_packs"]
    mask_pii = bool(opts["mask_pii"])
    teacher_complete_fn = opts["teacher_complete_fn"]
    student_complete_fn = opts["student_complete_fn"]
    judge_complete_fn = opts["judge_complete_fn"]
    pairwise_complete_fn = opts["pairwise_complete_fn"]

    from actuator.eval.behavioral import load_rubric_text
    from actuator.eval.providers import complete_text, require_capability, require_cli_isolation

    asked = _collect_teacher_prompts(prompts_file, prompts, spec)
    resolved_system = resolve_text_or_file(system_prompt, label="--system-prompt")
    system_sha = (
        "sha256:" + hashlib.sha256(resolved_system.encode("utf-8")).hexdigest()
        if resolved_system
        else None
    )
    resolved_rubric = load_rubric_text(rubric)
    effective_tokens = (
        int(opts["max_new_tokens"])
        if opts["max_new_tokens"] is not None
        else (spec.max_new_tokens if spec is not None else 1024)
    )
    effective_seed = spec.seed if spec is not None else int(opts["seed"])
    temperature = float(opts["temperature"])

    teacher_spec = _resolve_teacher_spec(spec, teacher)
    teacher_base_url = _resolve_teacher_base_url(spec, teacher, teacher_spec)
    use_local_hf = (
        teacher is None
        and spec is not None
        and spec.teacher is None
        and spec.backend == "transformers"
    )
    parsed_teacher, teacher_notice = (
        preflight_provider(
            teacher_spec,
            "generation",
            context="teacher data generation",
            emit=True,
            base_url=teacher_base_url,
        )
        if (teacher_complete_fn is None and not use_local_hf)
        else (None, None)
    )
    if judge is not None:
        require_capability(judge, "rubric_facts", context="teacher dataset filtering")
        if judge_complete_fn is None:
            require_cli_isolation(judge, context="teacher dataset filtering")
        if with_student is not None or student_complete_fn is not None:
            require_capability(judge, "pairwise", context="teacher-vs-student preference filtering")
            if pairwise_complete_fn is None:
                require_cli_isolation(judge, context="teacher-vs-student preference filtering")

    out_dir = Path(out)
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    paired_path = out_dir / "paired_all.jsonl"
    refuse_existing_paths(
        (sft_path, dpo_path, paired_path),
        f"{out_dir}: already holds generated dataset files; choose a new --out directory.",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    contaminated_map, contamination_reports = (
        _find_contaminated_indices(asked, eval_packs, source=source) if eval_packs else ({}, {})
    )
    local_teacher_fn: Callable[[Sequence[Any], int], list[str]] | None = None
    if teacher_complete_fn is None and use_local_hf:
        from actuator.adapters.inference.transformers import chat_completer

        t_msgs: list[Any] = [
            (
                [
                    {"role": "system", "content": resolved_system},
                    {"role": "user", "content": r["prompt"]},
                ]
                if resolved_system
                else [{"role": "user", "content": r["prompt"]}]
            )
            for r in asked
        ]
        local_teacher_fn = chat_completer(teacher_spec, effective_tokens, t_msgs)

    student_responses = _collect_student_replies(
        asked,
        contaminated_map,
        with_student=with_student,
        student_complete_fn=student_complete_fn,
        effective_tokens=effective_tokens,
        effective_seed=effective_seed,
    )
    has_student = with_student is not None or student_complete_fn is not None
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(asked):
        prompt_text = str(row["prompt"])
        provenance: dict[str, Any] = {
            "teacher": teacher_spec,
            "prompt_id": row.get("id", f"prompt-{idx}"),
            "prompt_index": idx,
            "seed": effective_seed,
            **({"system_prompt_sha256": system_sha} if system_sha else {}),
            **({"student": with_student} if with_student else {}),
            **({"judge": judge} if judge else {}),
            **({"mask_pii": True} if mask_pii else {}),
        }
        if idx in contaminated_map:
            paired_rows.append(
                {
                    "prompt": prompt_text,
                    "teacher_response": None,
                    "student_response": None,
                    "judge_scores": {},
                    "accepted": False,
                    "rejection_reason": f"contaminated_with:{contaminated_map[idx]}",
                    "provenance": provenance,
                }
            )
            continue
        try:
            if teacher_complete_fn is not None:
                teacher_reply = str(teacher_complete_fn(prompt_text, resolved_system))
            elif local_teacher_fn is not None:
                t_in: Any = (
                    [
                        {"role": "system", "content": resolved_system},
                        {"role": "user", "content": prompt_text},
                    ]
                    if resolved_system
                    else [{"role": "user", "content": prompt_text}]
                )
                teacher_reply = str(local_teacher_fn([t_in], effective_seed)[0])
            else:
                assert parsed_teacher is not None
                teacher_reply = complete_text(
                    parsed_teacher,
                    prompt_text,
                    system_prompt=resolved_system,
                    temperature=temperature,
                    max_tokens=effective_tokens,
                    mask_pii=mask_pii,
                    emit_notice=False,
                    required_capability="generation",
                )
        except ActuatorRefusal:
            raise
        except Exception as exc:
            paired_rows.append(
                {
                    "prompt": prompt_text,
                    "teacher_response": None,
                    "student_response": student_responses[idx],
                    "judge_scores": {},
                    "accepted": False,
                    "rejection_reason": f"teacher_error:{exc}",
                    "provenance": provenance,
                }
            )
            continue

        student_reply = student_responses[idx]
        accepted, rejection_reason, teacher_preferred, judge_scores = _judge_teacher_row(
            row,
            idx,
            teacher_reply,
            student_reply,
            judge=judge,
            resolved_rubric=resolved_rubric,
            mask_pii=mask_pii,
            judge_complete_fn=judge_complete_fn,
            pairwise_complete_fn=pairwise_complete_fn,
        )
        paired_rows.append(
            {
                "prompt": prompt_text,
                "teacher_response": teacher_reply,
                "student_response": student_reply,
                "judge_scores": judge_scores,
                "accepted": accepted,
                "rejection_reason": rejection_reason,
                "provenance": provenance,
            }
        )
        if accepted:
            sft_rows.append(_row(prompt_text, teacher_reply, provenance))
            if student_reply is not None and teacher_preferred:
                dpo_rows.append(
                    {
                        "prompt": [{"role": "user", "content": prompt_text}],
                        "chosen": [{"role": "assistant", "content": teacher_reply}],
                        "rejected": [{"role": "assistant", "content": student_reply}],
                        "provenance": {**provenance, "teacher_preferred": True},
                    }
                )

    write_jsonl_safe(paired_path, paired_rows)
    teacher_errors = [
        it
        for it in paired_rows
        if str(it.get("rejection_reason") or "").startswith("teacher_error:")
    ]
    resolved_endpoint = (
        parsed_teacher.base_url
        if (parsed_teacher is not None and parsed_teacher.base_url)
        else teacher_base_url
    )
    base_rec: dict[str, Any] = {
        "schema": TEACHER_GENERATION_SCHEMA,
        "source": source,
        "teacher": teacher_spec,
        **({"endpoint": resolved_endpoint} if resolved_endpoint else {}),
        "student": with_student,
        "judge": judge,
        "mask_pii": mask_pii,
        **({"provider_notice": teacher_notice} if teacher_notice else {}),
        **({"system_prompt_sha256": system_sha} if system_sha else {}),
        "total_prompts": len(asked),
        "teacher_errors": len(teacher_errors),
        "contaminated": len(contaminated_map),
        "contamination": contamination_reports,
        "finished": datetime.now(UTC).isoformat(),
    }
    if not sft_rows:
        status = "failed" if teacher_errors else "empty"
        if teacher_errors:
            reason = (
                f"{len(teacher_errors)} of {len(asked)} teacher call(s) failed ("
                f"{teacher_errors[0]['rejection_reason']}); 0 accepted rows produced"
            )
        elif len(contaminated_map) == len(asked):
            reason = (
                f"all {len(asked)} prompt(s) overlapped declared eval pack(s); 0 accepted "
                "rows produced"
            )
        else:
            reasons = sorted(
                {
                    str(it.get("rejection_reason") or "rejected")
                    for it in paired_rows
                    if not it.get("accepted")
                }
            )
            reason = (
                f"all {len(asked)} prompt(s) were rejected ("
                f"{', '.join(reasons[:3]) or 'all rows rejected'}); 0 accepted rows produced"
            )
        _write(
            out_dir,
            {
                **base_rec,
                "status": status,
                "reason": reason,
                "rows": 0,
                "sft_rows": 0,
                "dpo_rows": 0,
                "accepted": 0,
                "rejected": len(asked),
                "files": {"paired_all": str(paired_path)},
            },
        )
        raise DataRefusal(
            (
                f"Teacher dataset generation produced 0 usable rows ({status}): {reason}. "
                f"Audit log preserved at {paired_path}; no sft.jsonl or dpo.jsonl was written."
            )
        )

    write_jsonl_safe(sft_path, sft_rows)
    wrote_dpo = bool(has_student and dpo_rows)
    if wrote_dpo:
        write_jsonl_safe(dpo_path, dpo_rows)
    record = {
        **base_rec,
        "status": "complete",
        "rows": len(sft_rows),
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows) if has_student else 0,
        "accepted": len(sft_rows),
        "rejected": len(asked) - len(sft_rows),
        "files": {
            "sft": str(sft_path),
            **({"dpo": str(dpo_path)} if wrote_dpo else {}),
            "paired_all": str(paired_path),
        },
    }
    _write(out_dir, record)
    return record
