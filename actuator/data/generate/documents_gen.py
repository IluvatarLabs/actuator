"""Document Q&A and prompt-spec generation with source-passage grounding verification.

Uses canonical :func:`actuator.text.thinking.strip_thinking` for reasoning-block stripping.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.data._synth import pop_known_options
from actuator.data.generate.backends import _best, _ollama, _row, _transformers
from actuator.data.generate.teacher import (
    _resolve_teacher_base_url,
    _resolve_teacher_spec,
    _write,
    generate_teacher_dataset,
)
from actuator.data.rows import DataRefusal
from actuator.text.thinking import strip_thinking as _strip_thinking

if TYPE_CHECKING:
    from actuator.recipes.data import GenerateSpec

GENERATION_SCHEMA = "actuator.data-generation/v1"
CHUNK_CHARACTERS = 4000
PAIRS_PER_DOCUMENT = 25
DOCUMENT_TOKENS = 4096

QUESTIONS = (
    "Write {pairs} question-and-answer pairs from the passage below, to train a language model "
    "on what it says. Ask about the facts that matter most in the passage, and give each answer "
    "only from what the passage states.\n\n"
    "Reply with nothing but a JSON list of objects, each with a question and an answer: "
    '[{{"question": "...", "answer": "..."}}, ...]\n\n'
    "Passage:\n{text}"
)

GROUNDING_PROMPT = (
    "Verify whether the answer below is directly and accurately supported by the source passage. "
    "Reject any answer that contradicts the passage, adds facts not stated in the passage, or "
    "cannot be verified from the passage alone.\n\n"
    'Reply with nothing but a JSON object: {{"supported": true or false, "reason": "..."}}\n\n'
    "Source passage:\n{passage}\n\n"
    "Question: {question}\n"
    "Answer: {answer}"
)

_JSON = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```|(\[[\s\S]*\])")
_JSON_OBJ = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```|(\{[\s\S]*\})")

_GENERATE_OPT_DEFAULTS: dict[str, Any] = {
    "prompts_file": None,
    "system_prompt": None,
    "teacher": None,
    "with_student": None,
    "judge": None,
    "rubric": None,
    "eval_packs": (),
    "mask_pii": False,
    "verify_grounding": True,
    "dedupe": True,
    "near_dup_threshold": 0.85,
    "use_ocr": False,
    "allow_urls": False,
    "complete_fn": None,
    "grounding_complete_fn": None,
}


def _pieces(text: str) -> list[str]:
    pieces: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        if current and len(current) + len(paragraph) > CHUNK_CHARACTERS:
            pieces.append(current)
            sentences = current.split(". ")
            current = (". ".join(sentences[-3:]) + "\n\n" if len(sentences) > 3 else "") + paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current.strip():
        pieces.append(current)
    return pieces


def _questions(text: str) -> list[tuple[str, str]]:
    cleaned = _strip_thinking(text)
    candidates = [cleaned, *(a or b for a, b in _JSON.findall(cleaned))]
    raw = text.strip()
    if cleaned != raw:
        candidates.extend([raw, *(a or b for a, b in _JSON.findall(raw))])
    for found in candidates:
        try:
            items = json.loads(found)
        except ValueError:
            continue
        if isinstance(items, list):
            return [
                (str(it["question"]).strip(), str(it["answer"]).strip())
                for it in items
                if isinstance(it, dict)
                and str(it.get("question", "")).strip()
                and str(it.get("answer", "")).strip()
            ]
    return []


def _parse_grounding_verdict(text: str) -> tuple[bool, str]:
    cleaned = _strip_thinking(text)
    for cand in [cleaned, *(a or b for a, b in _JSON_OBJ.findall(cleaned))]:
        cand = cand.strip()
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            reason = str(parsed.get("reason") or "").strip()
            if "supported" in parsed:
                val = parsed["supported"]
                if isinstance(val, bool):
                    return val, reason
                if isinstance(val, str):
                    low = val.strip().lower()
                    if low in ("true", "yes", "supported", "pass"):
                        return True, reason
                    if low in ("false", "no", "unsupported", "fail"):
                        return False, reason
            if "verdict" in parsed:
                low = str(parsed["verdict"]).strip().lower()
                if low in ("supported", "pass", "yes", "true"):
                    return True, reason
                if low in ("unsupported", "fail", "no", "false"):
                    return False, reason
    lowered = cleaned.strip().lower()
    kv = re.match(
        r"^(?:supported|verdict)\s*[:=]\s*(true|false|yes|no|supported|unsupported)\b", lowered
    )
    if kv:
        return (kv.group(1) in ("true", "yes", "supported")), ""
    if re.match(r"^(?:yes|supported|true)\s*(?:[.!]\s*)?$", lowered):
        return True, ""
    if re.match(r"^(?:no|unsupported|false)\s*(?:[.!]\s*)?$", lowered):
        return False, ""
    return False, "unparseable_grounding_verdict"


def _compute_document_coverage(
    doc_meta: Mapping[int, Mapping[str, Any]], kept_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    covered_by_doc: dict[int, set[int]] = {doc_idx: set() for doc_idx in doc_meta}
    for row in kept_rows:
        prov = row.get("provenance")
        if isinstance(prov, Mapping):
            di = prov.get("document")
            pi = prov.get("piece")
            if isinstance(di, int) and isinstance(pi, int) and di in covered_by_doc:
                covered_by_doc[di].add(pi)

    per_doc: list[dict[str, Any]] = []
    total_all = cov_all = 0
    for doc_idx in sorted(doc_meta):
        info = doc_meta[doc_idx]
        tc = int(info.get("total_chunks", 0))
        cc = len(covered_by_doc.get(doc_idx, set()))
        total_all += tc
        cov_all += cc
        per_doc.append(
            {
                "document": doc_idx,
                "name": str(info.get("name", f"document-{doc_idx}")),
                "total_chunks": tc,
                "covered_chunks": cc,
                "coverage_ratio": round(cc / tc, 4) if tc > 0 else 0.0,
            }
        )
    return {
        "total_documents": len(per_doc),
        "total_chunks": total_all,
        "covered_chunks": cov_all,
        "coverage_ratio": round(cov_all / total_all, 4) if total_all > 0 else 0.0,
        "documents": per_doc,
    }


def _asks_with_meta(
    spec: GenerateSpec | None,
    documents: str | Path | None,
    count: int = PAIRS_PER_DOCUMENT,
    *,
    use_ocr: bool = False,
    allow_urls: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
    if documents is None:
        assert spec is not None
        asked = [dict(e) if isinstance(e, dict) else {"prompt": e} for e in spec.prompts]
        return asked, [{} for _ in asked], {}
    from actuator.data.documents import read_documents

    asked: list[dict[str, Any]] = []
    origins: list[dict[str, Any]] = []
    doc_meta: dict[int, dict[str, Any]] = {}
    for number, (doc_name, text) in enumerate(
        read_documents(documents, use_ocr=use_ocr, allow_urls=allow_urls)
    ):
        pieces = _pieces(text)
        doc_meta[number] = {"document": number, "name": doc_name, "total_chunks": len(pieces)}
        share = max(1, count // len(pieces))
        for p_num, piece in enumerate(pieces):
            asked.append(
                {"prompt": QUESTIONS.format(pairs=share, text=piece), "source_passage": piece}
            )
            origins.append({"document": number, "document_name": doc_name, "piece": p_num})
    if not asked:
        raise DataRefusal(f"{documents}: no text was found to write questions from")
    return asked, origins, doc_meta


def _asks(
    spec: GenerateSpec, documents: str | Path | None, count: int = PAIRS_PER_DOCUMENT
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    asked, origins, _ = _asks_with_meta(spec, documents, count)
    return asked, origins


def _validate_generate_inputs(
    spec: GenerateSpec | None,
    documents: str | Path | None,
    best_of: int,
    reward: str | None,
    pairs: bool,
    count: int | None,
    opts: Mapping[str, Any],
) -> None:
    if spec is None and documents is None:
        raise DataRefusal("the spec names no prompts; list them, or give --documents")
    if documents is not None:
        unsupported = [
            flag
            for flag, bad in (
                (
                    "--prompts",
                    opts["prompts_file"] is not None
                    or (spec is not None and spec.prompts_file is not None),
                ),
                (
                    "--system-prompt",
                    opts["system_prompt"] is not None
                    or (spec is not None and spec.system_prompt is not None),
                ),
                ("--with-student", opts["with_student"] is not None),
                ("--rubric", opts["rubric"] is not None),
                ("--eval-pack", bool(opts["eval_packs"])),
            )
            if bad
        ]
        if unsupported:
            raise DataRefusal(
                (
                    f"{', '.join(unsupported)} cannot be combined with --documents; document "
                    "Q&A generation uses a YAML spec or --teacher with optional --judge"
                )
            )
        if (
            spec is None
            and not (opts["teacher"] and str(opts["teacher"]).strip())
            and opts["complete_fn"] is None
        ):
            raise DataRefusal(
                (
                    "--documents requires a generation spec YAML or --teacher SPEC (e.g. "
                    "ollama/<model>, vllm://..., cli:claude, or openai/<model>)"
                )
            )
    if spec is not None and documents is not None and spec.prompts:
        raise DataRefusal(
            "the spec names prompts and --documents names documents; ask one or the other"
        )
    if documents is None and spec is not None and not spec.prompts:
        raise DataRefusal("the spec names no prompts; list them, or give --documents")
    if count is not None and (documents is None or count < 1):
        raise DataRefusal(
            "--count is how many questions to write from each document: 1 or more, with --documents"
        )
    if (best_of > 1) != (reward is not None) or (pairs and best_of < 2):
        raise DataRefusal(
            (
                "--best-of N (2 or more) and --reward SPEC go together: the reward picks the "
                "best of N answers (--pairs keeps the best and the worst as a pair)"
            )
        )
    if best_of > 1 and ((spec is not None and spec.samples > 1) or documents is not None):
        raise DataRefusal(
            (
                "--best-of asks each prompt N times and keeps one answer; it takes the "
                "spec's prompts with samples: 1"
            )
        )


def _build_completer(
    spec: GenerateSpec | None,
    asked: list[dict[str, Any]],
    *,
    documents: str | Path | None,
    batch: int,
    max_tokens: int,
    opts: Mapping[str, Any],
) -> Callable[[Sequence[str], int], list[str]]:
    if opts["complete_fn"] is not None:
        return opts["complete_fn"]
    teacher = opts["teacher"]
    if teacher or (
        spec is not None and (spec.teacher or spec.backend in ("vllm", "cli", "api", "provider"))
    ):
        from actuator.eval.providers import complete_text, parse_provider_spec

        p_spec = _resolve_teacher_spec(spec, teacher)
        parsed = parse_provider_spec(
            p_spec, base_url=_resolve_teacher_base_url(spec, teacher, p_spec)
        )
        return lambda prompts, _seed: [
            complete_text(
                parsed,
                p,
                temperature=0.0,
                max_tokens=max_tokens,
                mask_pii=opts["mask_pii"],
                required_capability="generation",
            )
            for p in prompts
        ]
    if spec is None:
        raise DataRefusal("generation requires a YAML spec or --teacher SPEC")
    if spec.backend == "ollama":
        return _ollama(spec, disable_thinking=(documents is not None))
    return _transformers(
        spec, batch, asked, enable_thinking=(False if documents is not None else None)
    )


def _grade_grounding_pair(
    complete: Callable[[Sequence[str], int], list[str]],
    passage: str,
    question: str,
    answer: str,
    seed: int,
    opts: Mapping[str, Any],
) -> tuple[bool, str]:
    g_prompt = GROUNDING_PROMPT.format(passage=passage, question=question, answer=answer)
    if opts["grounding_complete_fn"] is not None:
        raw = str(opts["grounding_complete_fn"](g_prompt))
    elif opts["judge"] is not None:
        from actuator.eval.providers import complete_text

        raw = complete_text(
            opts["judge"],
            g_prompt,
            temperature=0.0,
            max_tokens=256,
            mask_pii=opts["mask_pii"],
            required_capability="generation",
        )
    else:
        raw = str(complete([g_prompt], seed)[0])
    return _parse_grounding_verdict(raw)


def _process_doc_answer(
    text: str,
    passage: str,
    prov: Mapping[str, Any],
    *,
    complete: Callable[[Sequence[str], int], list[str]],
    seed: int,
    opts: Mapping[str, Any],
    doc_candidates: list[dict[str, Any]],
) -> tuple[bool, int, int]:
    extracted = _questions(text)
    if not extracted:
        return False, 0, 0
    kept_n = dropped_n = 0
    for q, a in extracted:
        if opts["verify_grounding"]:
            ok, g_reason = _grade_grounding_pair(complete, passage, q, a, seed, opts)
            if not ok:
                dropped_n += 1
                continue
            kept_n += 1
            r_prov = {
                **prov,
                "grounded": True,
                **({"grounding_reason": g_reason} if g_reason else {}),
            }
        else:
            r_prov = {**prov, "grounded": False}
        doc_candidates.append(_row(q, a, r_prov))
    return True, kept_n, dropped_n


def _run_generate_batches(
    stream: Any,
    out_path: Path,
    *,
    complete: Callable[[Sequence[str], int], list[str]],
    asked: Sequence[Mapping[str, Any]],
    origins: Sequence[Mapping[str, Any]],
    record: dict[str, Any],
    cfg: Mapping[str, Any],
) -> tuple[list[list[tuple[str, dict[str, Any]]]], list[dict[str, Any]], int, int]:
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    kept: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in asked]
    doc_candidates: list[dict[str, Any]] = []
    grounded_kept = ungrounded_dropped = 0
    best_of = int(cfg["best_of"])
    documents = cfg["documents"]
    total = int(cfg["total"])

    for sample in range(int(cfg["answers"])):
        seed = int(cfg["eff_seed"]) + sample
        for start in range(0, len(asked), DEFAULT_BATCH_SIZE):
            prompts = [r["prompt"] for r in asked[start : start + DEFAULT_BATCH_SIZE]]
            for off, text in enumerate(complete(prompts, seed)):
                index = start + off
                prov = {
                    "backend": cfg["eff_backend"],
                    "model": cfg["eff_model"],
                    "prompt_index": index,
                    "sample": sample,
                    "seed": seed,
                    "batch_size": cfg["batch"],
                    **origins[index],
                }
                if best_of > 1:
                    kept[index].append((text, prov))
                elif documents is not None:
                    ok_json, k_n, d_n = _process_doc_answer(
                        text,
                        str(asked[index].get("source_passage", "")),
                        prov,
                        complete=complete,
                        seed=seed,
                        opts=cfg["opts"],
                        doc_candidates=doc_candidates,
                    )
                    record["unread"] = record.get("unread", 0) + (0 if ok_json else 1)
                    grounded_kept += k_n
                    ungrounded_dropped += d_n
                else:
                    stream.write(json.dumps(_row(asked[index]["prompt"], text, prov)) + "\n")
                    record["rows"] += 1
            stream.flush()
            record["asked"] += len(prompts)
            if documents is not None:
                record["grounded_kept"], record["ungrounded_dropped"] = (
                    grounded_kept,
                    ungrounded_dropped,
                )
            _write(out_path, record)
            print(f"asked {record['asked']} of {total}", flush=True)
    return kept, doc_candidates, grounded_kept, ungrounded_dropped


def _refuse_empty_generation(
    out: Path, record: dict[str, Any], documents: str | Path | None, total: int, n_asked: int
) -> None:
    if documents is not None:
        if record.get("ungrounded_dropped", 0) > 0 and record.get("grounded_kept", 0) == 0:
            why = (
                f"all {record['ungrounded_dropped']} generated Q&A pair(s) were rejected by "
                "source-passage grounding verification"
            )
            advice = (
                "check that the model grounds answers in the source passage, or use a "
                "stronger model/judge"
            )
        else:
            why = (
                f"{record.get('unread', 0)} of {total} answers could not be read as the JSON "
                "list of questions and answers the prompt asks for"
            )
            advice = (
                "try a model that answers in that form, or a larger max_new_tokens in the "
                "spec if its answers were cut off"
            )
    else:
        why = (
            f"the answers to each of the {n_asked} prompts all earned the same reward, and a "
            "pair needs a better and a worse answer"
        )
        advice = (
            "try more answers a prompt (a larger --best-of), or prompts the model solves "
            "only sometimes (actuator data filter keeps those)"
        )
    record.update(
        status="empty",
        reason=f"{why}, so no rows were written",
        finished=datetime.now(UTC).isoformat(),
    )
    _write(out, record)
    raise DataRefusal(f"{record['reason']}: {advice}")


def generate(
    spec: GenerateSpec | None,
    out: str | Path,
    *,
    source: str,
    documents: str | Path | None = None,
    best_of: int = 1,
    reward: str | None = None,
    pairs: bool = False,
    count: int | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Write ``<out>/generated.jsonl`` and ``<out>/generation.json``; return the record."""
    opts = pop_known_options(options, _GENERATE_OPT_DEFAULTS, "generate")
    use_teacher = documents is None and any(
        (
            opts["prompts_file"] is not None,
            opts["system_prompt"] is not None,
            opts["teacher"] is not None,
            opts["with_student"] is not None,
            opts["judge"] is not None,
            opts["rubric"] is not None,
            bool(opts["eval_packs"]),
            spec is None,
            (
                spec is not None
                and (
                    spec.teacher is not None
                    or spec.prompts_file is not None
                    or spec.backend in ("vllm", "cli", "api", "provider")
                )
            ),
        )
    )
    if use_teacher:
        return generate_teacher_dataset(
            out=out,
            source=source,
            spec=spec,
            prompts_file=opts["prompts_file"] or (spec.prompts_file if spec is not None else None),
            system_prompt=opts["system_prompt"]
            if opts["system_prompt"] is not None
            else (spec.system_prompt if spec is not None else None),
            teacher=opts["teacher"] or (spec.teacher if spec is not None else None),
            with_student=opts["with_student"],
            judge=opts["judge"],
            rubric=opts["rubric"],
            eval_packs=opts["eval_packs"],
            mask_pii=bool(opts["mask_pii"]) or (spec.mask_pii if spec is not None else False),
        )

    _validate_generate_inputs(spec, documents, best_of, reward, pairs, count, opts)
    asked, origins, doc_meta = _asks_with_meta(
        spec,
        documents,
        PAIRS_PER_DOCUMENT if count is None else count,
        use_ocr=bool(opts["use_ocr"]),
        allow_urls=bool(opts["allow_urls"]),
    )
    if reward is not None:
        from actuator.probes.reward import reward_problem, spec_problem

        problem = spec_problem(reward) or reward_problem(reward, asked)
        if problem:
            raise DataRefusal(problem)

    eff_samples = spec.samples if spec is not None else 1
    eff_seed = spec.seed if spec is not None else 0
    eff_backend = (
        spec.backend if spec is not None else ("provider" if opts["teacher"] else "custom")
    )
    eff_model = (
        (spec.model or spec.teacher or "") if spec is not None else (opts["teacher"] or "custom")
    )
    eff_tokens = spec.max_new_tokens if spec is not None else DOCUMENT_TOKENS
    answers = best_of if best_of > 1 else eff_samples

    out_path = Path(out)
    final = out_path / "generated.jsonl"
    partial = out_path / "generated.jsonl.partial"
    if final.exists() or partial.exists():
        raise DataRefusal(f"{out_path}: already holds a generation; write a new one elsewhere")
    out_path.mkdir(parents=True, exist_ok=True)
    total = len(asked) * answers
    record: dict[str, Any] = {
        "schema": GENERATION_SCHEMA,
        "status": "partial",
        "source": source,
        "spec": spec.model_dump(mode="json")
        if spec is not None
        else {"backend": eff_backend, "model": eff_model},
        **(
            {
                "documents": str(documents),
                "verify_grounding": bool(opts["verify_grounding"]),
                "grounded_kept": 0,
                "ungrounded_dropped": 0,
                "near_duplicates_dropped": 0,
            }
            if documents is not None
            else {}
        ),
        **({"count": count} if count is not None else {}),
        **({"best_of": best_of, "reward": reward, "pairs": pairs} if best_of > 1 else {}),
        "rows": 0,
        "asked": 0,
        "of": total,
        "started": datetime.now(UTC).isoformat(),
    }
    _write(out_path, record)

    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    batch = (
        1
        if eff_backend in ("ollama", "provider", "api", "cli", "vllm", "custom")
        else DEFAULT_BATCH_SIZE
    )
    try:
        complete = _build_completer(
            spec, asked, documents=documents, batch=batch, max_tokens=eff_tokens, opts=opts
        )
        with partial.open("w", encoding="utf-8") as stream:
            kept, doc_candidates, grounded_kept, ungrounded_dropped = _run_generate_batches(
                stream,
                out_path,
                complete=complete,
                asked=asked,
                origins=origins,
                record=record,
                cfg={
                    "best_of": best_of,
                    "documents": documents,
                    "total": total,
                    "answers": answers,
                    "eff_seed": eff_seed,
                    "eff_backend": eff_backend,
                    "eff_model": eff_model,
                    "batch": batch,
                    "opts": opts,
                },
            )
            if documents is not None:
                if doc_candidates and opts["dedupe"]:
                    from actuator.data.quality import deduplicate_near_duplicates

                    final_rows, nd_dropped, _ = deduplicate_near_duplicates(
                        doc_candidates, threshold=float(opts["near_dup_threshold"])
                    )
                else:
                    final_rows = doc_candidates
                    nd_dropped = 0
                for row in final_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                record.update(
                    rows=len(final_rows),
                    grounded_kept=grounded_kept,
                    ungrounded_dropped=ungrounded_dropped,
                    near_duplicates_dropped=nd_dropped,
                    coverage=_compute_document_coverage(doc_meta, final_rows),
                )
            if best_of > 1:
                for row in _best(asked, kept, str(reward), pairs=pairs):
                    stream.write(json.dumps(row) + "\n")
                    record["rows"] += 1
                if pairs:
                    record["alike"] = len(asked) - record["rows"]
    except (OSError, ValueError, KeyError) as exc:
        record["reason"] = f"{type(exc).__name__}: {exc}"
        _write(out_path, record)
        raise DataRefusal(
            (
                f"generation stopped after {record['rows']} rows ({record['reason']}); "
                f"{partial} is kept and is not a dataset"
            )
        ) from None

    if not record["rows"]:
        _refuse_empty_generation(out_path, record, documents, total, len(asked))
    partial.replace(final)
    record.update(status="complete", finished=datetime.now(UTC).isoformat())
    _write(out_path, record)
    return record
