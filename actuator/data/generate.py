"""``actuator data generate``: rows written by a model, teacher, or from documents."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Any

from actuator.data.filter import FILTER_TOKENS as FILTER_TOKENS, Scorer
from actuator.data.filter import filter_record as filter_record, filter_spec
from actuator.data.rows.types import DataRefusal
from actuator.data.synth import (
    Answer,
    BatchSynthPipeline,
    LeftOut,
    answered,
    found_in,
    in_process,
    load_prompts,
    now,
    preferred,
    prompt_rows,
    ready,
    refuse_existing,
    served,
    some,
    text_digest,
    unread,
    usable,
    verdict,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.behavioral import load_behavioral_pack, load_rubric_text
from actuator.eval.judge_llm import evaluate_pairwise, text_or_file
from actuator.eval.providers import provider_egress_notice
from actuator.eval.spec import DEFAULT_BATCH_SIZE, prompts_for
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl
from actuator.runtime._process import answer_module

TEACHER_GENERATION_SCHEMA = "actuator.teacher-data-generation/v1"
GENERATION_SCHEMA = "actuator.data-generation/v1"
CHUNK_CHARACTERS = 4000
PAIRS_PER_DOCUMENT = 25
DOCUMENT_TOKENS = 4096
TEACHER_TOKENS = 1024
_SERVED_BACKENDS = ("vllm", "cli", "api", "provider")
_RUBRIC = (
    "Accept responses that directly, accurately, and coherently answer the user prompt "
    "without unwanted refusals, deflections, or policy violations."
)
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


@dataclass(frozen=True)
class GenerateOptions:
    prompts_file: str | None = None
    system_prompt: str | None = None
    teacher: str | None = None
    with_student: str | None = None
    judge: str | None = None
    rubric: str | None = None
    eval_packs: Sequence[str] = ()
    mask_pii: bool = False
    documents: str | None = None
    count: int | None = None
    use_ocr: bool = False
    allow_urls: bool = False
    verify_grounding: bool = True
    best_of: int = 1
    reward: str | None = None
    pairs: bool = False


def _provider(spec: Any, asked: GenerateOptions) -> tuple[str, str | None]:
    teacher = (asked.teacher or "").strip()
    own = "" if spec is None else (spec.teacher or "").strip()
    if teacher and teacher != own:
        return teacher, None
    if own or spec.backend not in ("ollama", "vllm", "cli"):
        named = own or spec.model
        given = spec.backend in ("api", "provider") and "endpoint" in spec.model_fields_set
        return named, spec.endpoint if given and "://" not in named else None
    if spec.backend == "cli":
        return f"cli:{spec.model.removeprefix('cli:')}", None
    host = spec.endpoint.rstrip("/")
    if host == "http://localhost:11434":
        return f"{spec.backend}/{spec.model}", None
    return f"{spec.backend}://{host}{'/' if spec.backend == 'ollama' else '#'}{spec.model}", None


def _writer(
    spec: Any, asked: GenerateOptions, prompts: Sequence[str], samples: int = 1
) -> BatchSynthPipeline:
    docs = asked.documents is not None
    pipe = BatchSynthPipeline(
        None,
        judge=asked.judge,
        rubric=load_rubric_text(asked.rubric),
        mask_pii=asked.mask_pii,
        system_prompt=text_or_file(asked.system_prompt, "--system-prompt"),
        max_tokens=spec.max_new_tokens if spec else DOCUMENT_TOKENS if docs else TEACHER_TOKENS,
        reasoning_effort="off" if docs else None,
    )
    own = spec is not None and not asked.teacher
    if own and spec.backend == "transformers":
        pipe.local = in_process(
            spec.model,
            pipe.asked(prompts),
            pipe.max_tokens,
            enable_thinking=False if docs else None,
        )
    elif own and samples > 1:
        ask = served(
            spec.endpoint,
            {"model": spec.model, "max_tokens": spec.max_new_tokens},
            allow_private_lan=True,
            allow_insecure_http=True,
        )

        def served_batch(batch: Sequence[Any], seed: int) -> list[list[Answer]]:
            return [ask(p, seed) for p in batch]

        pipe.local = served_batch
    else:
        teacher, address = _provider(spec, asked)
        pipe.writer = ready(teacher, "generation", "data generation", base_url=address)
    return pipe


def _overlaps(
    prompts: Sequence[str], packs: Sequence[str], source: str
) -> tuple[dict[int, str], dict[str, Any]]:
    from actuator.data.rows.splitting import _covered

    found: dict[int, str] = {}
    reports = {}
    rows = [{"prompt": p} for p in prompts]
    for pack in filter(None, (str(n).strip() for n in packs)):
        try:
            tests = list(prompts_for(pack))
        except (ActuatorRefusal, KeyError, OSError, ValueError):
            tests = [row.prompt for row in load_behavioral_pack(pack).rows]
        reports[pack] = _covered(source, "prompt-only", rows, tests)
        for index in reports[pack]["overlapping_rows"]:
            found.setdefault(index, pack)
    return found, reports


def _prefer_teacher(
    pipe: BatchSynthPipeline, prompt: str, reply: str, baseline: str
) -> tuple[bool, dict[str, Any]]:
    if pipe.judge is None:
        better = bool(baseline.strip()) and reply.strip() != baseline.strip()
        return better, {
            "preference_basis": "unjudged_teacher_over_student",
            "teacher_preferred": better,
        }
    pw = evaluate_pairwise(
        [{"prompt": prompt, "original": baseline, "trained": reply}],
        pipe.judge,
        criteria=pipe.rubric,
        mask_pii=pipe.mask_pii,
    )
    item = pw.items[0] if pw.items else None
    better = (pw.wins, pw.losses, pw.errors) == (1, 0, 0)
    return better, {
        "pairwise": {
            "outcome": item.outcome if item else "error",
            "consistent": bool(item and item.consistent),
            "teacher_preferred": better,
        }
    }


def _from_teacher(
    spec: Any, out: Path, asked: GenerateOptions, rows: list[dict[str, Any]], source: str
) -> dict[str, Any]:
    refuse_existing(out, "sft.jsonl", "dpo.jsonl", "paired_all.jsonl")
    prompts = [str(row["prompt"]) for row in rows]
    pipe = _writer(spec, asked, prompts)
    teacher, address = _provider(spec, asked)
    if asked.judge:
        ready(asked.judge, "rubric_facts", "teacher dataset filtering")
        if asked.with_student:
            ready(asked.judge, "pairwise", "teacher-vs-student preference filtering")
    seed = spec.seed if spec else 0
    overlapping, reports = _overlaps(prompts, asked.eval_packs, source)
    student: dict[int, str] = {}
    if asked.with_student and len(overlapping) < len(rows):
        clean = [i for i in range(len(rows)) if i not in overlapping]
        clean_prompts = [prompts[i] for i in clean]
        said = in_process(asked.with_student, clean_prompts, pipe.max_tokens)(clean_prompts, seed)
        student = {i: ans.text for i, (ans,) in zip(clean, said, strict=True)}
    system = some(system_prompt_sha256=pipe.system_prompt and text_digest(pipe.system_prompt))
    shared = system | some(student=asked.with_student, judge=asked.judge, mask_pii=asked.mask_pii)
    entries = []
    sft = []
    dpo = []
    for i, row in enumerate(rows):
        about = {
            "teacher": teacher,
            "prompt_id": row["id"],
            "prompt_index": i,
            "seed": seed,
            **shared,
        }
        scores: dict[str, Any] = {}
        reply = None
        reason = None
        try:
            if i in overlapping:
                raise LeftOut("contaminated_with", overlapping[i])
            reply = usable(pipe.ask(prompts[i], seed))
            scores = some(rubric=pipe.accept(row, reply, _RUBRIC))
            sft.append(answered(prompts[i], reply, about))
            if i in student:
                better, compared = _prefer_teacher(pipe, prompts[i], reply, student[i])
                scores |= compared
                if better:
                    dpo.append(
                        preferred(
                            prompts[i], reply, student[i], {**about, "teacher_preferred": True}
                        )
                    )
        except LeftOut as left:
            reason = str(left)
            scores = left.scores
        entries.append(
            {
                "prompt": prompts[i],
                "teacher_response": reply,
                "student_response": student.get(i),
                "judge_scores": scores,
                "accepted": reason is None,
                "rejection_reason": reason,
                "provenance": about,
            }
        )
    made = {"sft": sft, "dpo": dpo, "paired_all": entries}
    files = {
        name: str(atomic_write_jsonl(out / f"{name}.jsonl", held, mode=0o644))
        for name, held in made.items()
        if held
    }
    reasons = sorted({e["rejection_reason"] for e in entries if not e["accepted"]})
    failed = sum(str(e["rejection_reason"]).startswith("teacher_error:") for e in entries)
    remote = pipe.local is None
    record = {
        "schema": TEACHER_GENERATION_SCHEMA,
        "source": source,
        "teacher": teacher,
        **some(endpoint=remote and (pipe.writer.base_url or address)),
        "student": asked.with_student,
        "judge": asked.judge,
        "mask_pii": asked.mask_pii,
        **some(provider_notice=remote and provider_egress_notice(pipe.writer)),
        **system,
        "total_prompts": len(rows),
        "teacher_errors": failed,
        "contaminated": len(overlapping),
        "contamination": reports,
        "finished": now(),
        "status": "complete" if sft else "failed" if failed else "empty",
        "rows": len(sft),
        "sft_rows": len(sft),
        "dpo_rows": len(dpo),
        "accepted": len(sft),
        "rejected": len(rows) - len(sft),
        "judge_unread": unread(e["rejection_reason"] for e in entries),
        "files": files,
    }
    if not sft:
        record["reason"] = f"0 of {len(rows)} prompt(s) gave a row ({', '.join(reasons[:3])})"
    atomic_write_json(out / "generation.json", record, indent=1, mode=0o644)
    if not sft:
        raise DataRefusal(f"{record['reason']}; why each was left out is in {files['paired_all']}")
    return record


def _passages(asked: GenerateOptions) -> list[tuple[int, str, int, str, int]]:
    from actuator.data.documents import read_documents

    found = []
    for num, (name, text) in enumerate(
        read_documents(str(asked.documents), use_ocr=asked.use_ocr, allow_urls=asked.allow_urls)
    ):
        pieces: list[str] = []
        current = ""
        for para in text.split("\n\n"):
            if current and len(current) + len(para) > CHUNK_CHARACTERS:
                pieces.append(current)
                sents = current.split(". ")
                current = (". ".join(sents[-3:]) + "\n\n" if len(sents) > 3 else "") + para
            else:
                current = f"{current}\n\n{para}" if current else para
        pieces.append(current)
        pairs = max(1, (asked.count or PAIRS_PER_DOCUMENT) // len(pieces))
        found += [(num, name, at, piece, pairs) for at, piece in enumerate(pieces)]
    return found


def _questions(text: str) -> list[tuple[str, str]]:
    decoder = json.JSONDecoder()
    pairs = []
    at = text.find("{")
    while at != -1:
        try:
            held, end = decoder.raw_decode(text, at)
        except ValueError:
            at = text.find("{", at + 1)
            continue
        q = str(held.get("question") or "").strip() if isinstance(held, Mapping) else ""
        a = str(held.get("answer") or "").strip() if isinstance(held, Mapping) else ""
        if q and a:
            pairs.append((q, a))
        at = text.find("{", end if q and a else at + 1)
    return pairs


def _coverage(
    passages: Sequence[tuple[int, str, int, str, int]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    used = {(row["provenance"]["document"], row["provenance"]["piece"]) for row in rows}

    def share(pieces: Sequence[tuple[int, str, int, str, int]]) -> dict[str, Any]:
        covered = sum((p[0], p[2]) in used for p in pieces)
        return {
            "total_chunks": len(pieces),
            "covered_chunks": covered,
            "coverage_ratio": round(covered / len(pieces), 4),
        }

    docs = []
    for num, grp in groupby(passages, key=lambda p: p[0]):
        group = list(grp)
        if group:
            docs.append({"document": num, "name": group[0][1], **share(group)})
    return {"total_documents": len(docs), **share(passages), "documents": docs}


def _check(spec: Any, asked: GenerateOptions) -> None:
    docs = asked.documents is not None
    if not docs and not spec.prompts:
        raise DataRefusal("the spec names no prompts; list them, or give --documents")
    barred = {
        "the spec's prompts": spec and spec.prompts,
        "--prompts": asked.prompts_file or (spec and spec.prompts_file),
        "--system-prompt": asked.system_prompt or (spec and spec.system_prompt),
        "--with-student": asked.with_student,
        "--rubric": asked.rubric,
        "--eval-pack": asked.eval_packs,
    }
    given = [flag for flag, val in barred.items() if val]
    if docs and given:
        raise DataRefusal(f"{', '.join(given)} cannot be combined with --documents")
    if asked.count is not None and (asked.count < 1 or not docs):
        raise DataRefusal("--count, 1 or more, is how many questions --documents get for each")
    several = asked.best_of > 1
    if several != (asked.reward is not None) or (asked.pairs and not several):
        raise DataRefusal(
            "--best-of N (2 or more) and --reward SPEC go together (--pairs keeps best and worst)"
        )
    if several and (docs or spec.samples > 1):
        raise DataRefusal("--best-of takes the spec's prompts with samples: 1")


def _keep_best(
    prompts: Sequence[Mapping[str, Any]],
    score: Scorer,
    answers: Sequence[Sequence[tuple[str, dict[str, Any]]]],
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    rows = []
    given = [[Answer(reply) for reply, _ in group] for group in answers]
    for row, group, scores in zip(prompts, answers, score(prompts, given), strict=True):
        scored = [(val, i) for i, val in enumerate(scores) if math.isfinite(val)]
        if not scored:
            continue
        high, best = max(scored, key=lambda s: (s[0], -s[1]))
        low, worst = min(scored)
        reply, about = group[best]
        about = {**about, "reward": high, "best_of": len(group)}
        if not pairs:
            rows.append(answered(row["prompt"], reply, about))
        elif high != low:
            rejected, other = group[worst]
            about |= {"rejected_sample": other["sample"], "rejected_reward": low}
            rows.append(preferred(row["prompt"], reply, rejected, about))
    return rows


def _ground_passage(
    pipe: BatchSynthPipeline,
    passage: tuple[int, str, int, str, int],
    reply: str,
    about: dict[str, Any],
    asked: GenerateOptions,
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    meta = {**about, "document": passage[0], "document_name": passage[1], "piece": passage[2]}
    pairs = found_in(reply, _questions)
    record["unread"] += not pairs
    kept = []
    for q, a in pairs:
        grounded: dict[str, Any] = {"grounded": asked.verify_grounding}
        if asked.verify_grounding:
            g_ask = GROUNDING_PROMPT.format(passage=passage[3], question=q, answer=a)
            g_said = (
                pipe.replies([g_ask])[0]
                if pipe.judge is None
                else pipe.judged(g_ask, max_tokens=256)
            )
            supported, reason = verdict(g_said, plain=True)
            record["grounded_kept" if supported else "ungrounded_dropped"] += 1
            record["judge_unread"] += unread([reason])
            if not supported:
                continue
            grounded |= some(grounding_reason=reason)
        kept.append(answered(q, a, meta | grounded))
    return kept


def generate(spec: Any, out: str | Path, asked: GenerateOptions, *, source: str) -> dict[str, Any]:
    """Write the rows and ``generation.json`` into ``out``; the record is returned."""
    folder = Path(out)
    given = (
        asked.teacher,
        asked.prompts_file,
        asked.system_prompt,
        asked.with_student,
        asked.judge,
        asked.rubric,
        asked.eval_packs,
    )
    served_mode = spec is None or spec.backend in _SERVED_BACKENDS
    taught = (
        served_mode or any((spec.teacher, spec.prompts_file, *given))
    ) and asked.documents is None
    if spec is None and not (asked.teacher or "").strip():
        raise DataRefusal(
            "Provide --teacher SPEC (e.g. vllm://..., ollama/<model>, cli:claude, openai/<model>) "
            "or a YAML spec."
        )
    if not taught:
        _check(spec, asked)
    if spec is not None:
        asked = replace(
            asked,
            teacher=asked.teacher or spec.teacher,
            mask_pii=asked.mask_pii or spec.mask_pii,
            system_prompt=asked.system_prompt or spec.system_prompt,
        )
    if taught:
        file = asked.prompts_file or (spec and spec.prompts_file)
        rows = load_prompts(file) if file else prompt_rows(spec.prompts if spec else ())
        if not rows:
            raise DataRefusal("No prompts: pass --prompts FILE or list them in the spec.")
        return _from_teacher(spec, folder, asked, rows, source)
    passages = _passages(asked) if asked.documents is not None else []
    prompts = [{"prompt": QUESTIONS.format(pairs=p[4], text=p[3])} for p in passages] or [
        dict(e) if isinstance(e, Mapping) else {"prompt": e} for e in spec.prompts
    ]
    score = None if asked.reward is None else Scorer(prompts, asked.reward, None, None)
    samples = max(asked.best_of, spec.samples if spec else 1)
    refuse_existing(folder, "generated.jsonl")
    written = (
        spec.model_dump(mode="json") if spec else {"backend": "provider", "model": asked.teacher}
    )
    record: dict[str, Any] = {
        "schema": GENERATION_SCHEMA,
        "status": "partial",
        "source": source,
        "spec": {**written, "model": written["model"] or asked.teacher or ""},
        "asked": 0,
        "of": len(prompts) * samples,
        "started": now(),
        **some(count=asked.count),
    }
    if passages:
        counts = (
            "grounded_kept",
            "ungrounded_dropped",
            "near_duplicates_dropped",
            "unread",
            "judge_unread",
        )
        record |= {
            "documents": str(asked.documents),
            "verify_grounding": asked.verify_grounding,
            **dict.fromkeys(counts, 0),
        }
    if score:
        record |= {"best_of": asked.best_of, "reward": asked.reward, "pairs": asked.pairs}
    record_file = folder / "generation.json"
    out_rows: list[dict[str, Any]] = []

    def save(**facts: Any) -> None:
        record.update(rows=len(out_rows), **facts)
        atomic_write_json(record_file, record, indent=1, mode=0o644)

    save()
    try:
        pipe = _writer(spec, asked, [r["prompt"] for r in prompts], samples)
        answers: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in prompts]
        shared = {k: record["spec"][k] for k in ("backend", "model")}
        batch = DEFAULT_BATCH_SIZE if pipe.local else 1
        seed = spec.seed if spec else 0
        for sample in range(samples):
            at = {"sample": sample, "seed": seed + sample, "batch_size": batch}
            for start in range(0, len(prompts), DEFAULT_BATCH_SIZE):
                chunk = [r["prompt"] for r in prompts[start : start + DEFAULT_BATCH_SIZE]]
                for i, reply in enumerate(pipe.replies(chunk, seed + sample), start):
                    about = {**shared, "prompt_index": i, **at}
                    if passages:
                        out_rows += _ground_passage(pipe, passages[i], reply, about, asked, record)
                    elif score:
                        answers[i].append((reply, about))
                    else:
                        out_rows.append(answered(prompts[i]["prompt"], reply, about))
                save(asked=record["asked"] + len(chunk))
                print(f"asked {record['asked']} of {record['of']}", flush=True)
        if passages:
            from actuator.data.quality import deduplicate_near_duplicates

            out_rows, dropped, _ = deduplicate_near_duplicates(out_rows)
            record["near_duplicates_dropped"] = dropped
            record["coverage"] = _coverage(passages, out_rows)
        elif score:
            out_rows = _keep_best(prompts, score, answers, pairs=asked.pairs)
            record.update(some(alike=asked.pairs and len(prompts) - len(out_rows)))
    except (LeftOut, OSError, ValueError, KeyError) as exc:
        partial = folder / "generated.jsonl.partial"
        if out_rows:
            atomic_write_jsonl(partial, out_rows, mode=0o644)
        save(reason=f"{type(exc).__name__}: {exc}")
        raise DataRefusal(
            f"generation stopped after {len(out_rows)} rows ({record['reason']}); "
            f"{partial} is kept and is not a dataset"
        ) from None
    if out_rows:
        atomic_write_jsonl(folder / "generated.jsonl", out_rows, mode=0o644)
        save(status="complete", finished=now())
        return record
    dropped_un = record.get("ungrounded_dropped")
    if dropped_un:
        lost = record["judge_unread"]
        no_v = f"; {lost} of its replies were neither JSON nor a plain yes or no" if lost else ""
        why = (
            f"the judge found none of the {dropped_un} answers supported by the passage they "
            f"were written from{no_v}; try a stronger model or judge"
        )
    elif passages:
        why = (
            f"{record['unread']} of {record['of']} replies were not a JSON list of questions and "
            "answers; try another model, or a larger max_new_tokens"
        )
    else:
        why = (
            f"the answers to each of the {len(prompts)} prompts all earned the same reward; "
            "try a larger --best-of, or filter prompts with actuator data filter"
        )
    save(status="empty", finished=now(), reason=f"no rows were written: {why}")
    raise DataRefusal(record["reason"])


if __name__ == "__main__":
    answer_module(filter_spec)
