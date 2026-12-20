"""``actuator data generate`` and ``actuator data filter``: rows written by a local model, each
with its provenance.

Two backends, both on this machine: an Ollama server reached over
loopback through its own ``/api/chat`` (stdlib ``urllib``), or a ``transformers`` model
loaded here on this machine's device and asked through its tokenizer's chat template. Each
sampled completion uses the model's own sampling defaults with a recorded seed (``spec.seed +
sample``); rows come out sample by sample, each sample's prompts asked in batches of the
measurements' batch size (``actuator.eval.runtime.DEFAULT_BATCH_SIZE``). A transformers answer
depends on the prompts batched with it (the seed is set once per batch, and the batch is
left-padded), so each row's provenance records the batch size that reproduces it beside its
seed and prompt index; Ollama answers each prompt in a request of its own, batch size 1.

What a generation writes, by its arguments:

- by default, every answer as a row;
- ``documents``: question-and-answer rows the model writes from your documents (PDF, Word,
  Markdown, text; ``data.documents.texts``): paragraphs packed into chunks of 4,000 characters
  with the last three sentences carried over, targeting 25 QA pairs per document shared across
  its chunks, prompted as JSON;
- ``best_of=N`` with ``reward``: N answers a prompt, graded by the reward grammar GRPO uses
  (``probes.reward``, called as TRL calls it, ``adapters.trl.measure.grade``), and the best one
  kept (best-of-N, as RAFT keeps it); with ``pairs``, the best as ``chosen`` and the worst as
  ``rejected``, a prompt whose answers all scored alike left out.

:func:`filter_prompts` keeps the prompts GRPO can learn from: by default those whose sampled
answers, with GRPO's own sampling, do not all earn the same reward (a group of equal rewards has
no advantage and no gradient, which TRL logs as ``frac_reward_zero_std``; DAPO's dynamic sampling
drops such groups); given a pass-rate band (``min_pass``/``max_pass``), those the model solves at
a rate inside it.

None of this is a library Actuator can depend on (data-designer and synthetic-data-kit are not
installed beside it), so it is a thin layer over the writer below, the local model and the
reward grammar, reimplemented.

**A partial generation is never a dataset.** Rows are appended to
``generated.jsonl.partial``, a name no reader accepts as data, and the file is renamed
to ``generated.jsonl`` only after the last row is written. ``generation.json`` says
``partial``, with the rows written so far, from before the model loads until the rename,
so any stop (a refusal, a crash, a cancel's SIGTERM) leaves the partial file and a record
saying so. No file named as a dataset exists until every row does. A generation that writes
no rows (no answer from documents could be read, or under ``pairs`` every prompt's answers
scored alike) is refused, and its record says ``empty``, never ``complete``.

Each row is TRL's conversational prompt-completion format, so training applies the
model's chat template and learns only the completion:
``{"prompt": [user turn], "completion": [assistant turn], "provenance": {...}}``; a pair is
``{"prompt", "chosen", "rejected", "provenance"}``.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import hashlib
import inspect
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal
from actuator.recipes.data import GenerateSpec

__all__ = [
    "FILTER_SCHEMA",
    "GENERATION_SCHEMA",
    "TEACHER_GENERATION_SCHEMA",
    "filter_by_pass_rate",
    "filter_prompts",
    "filter_record",
    "generate",
    "generate_teacher_dataset",
    "load_prompt_rows",
]

GENERATION_SCHEMA = "actuator.data-generation/v1"
TEACHER_GENERATION_SCHEMA = "actuator.teacher-data-generation/v1"
FILTER_SCHEMA = "actuator.data-filter/v1"

OLLAMA_TIMEOUT_SECONDS = 600
"""One request's wall-clock limit: a long completion from a large local model, not a hang."""

CHUNK_CHARACTERS = 4000
"""synthetic-data-kit's ``generation.chunk_size`` (``config.yaml:52``)."""

PAIRS_PER_DOCUMENT = 25
"""synthetic-data-kit's ``generation.num_pairs`` (``config.yaml:59``): the questions written from
each document when ``--count`` does not say."""

DOCUMENT_TOKENS = 4096
"""synthetic-data-kit's ``generation.max_tokens`` (``config.yaml``): the longest answer of the
model writing one piece's questions, where a request gives none (the Job API's documents-to-
examples job writes its spec with it)."""

# Asks for {pairs} question-and-answer pairs about the facts that matter in one piece of a
# document, each answer taken from the piece itself, returned as nothing but a JSON list of
# {"question", "answer"} objects (the shape _questions reads). The method, pairs written from a
# document's chunks, follows synthetic-data-kit 0.0.5's ``qa_generation`` step; the wording is
# Actuator's own.
QUESTIONS = (
    "Write {pairs} question-and-answer pairs from the passage below, to train a language model "
    "on what it says. Ask about the facts that matter most in the passage, and give each answer "
    "only from what the passage states.\n\n"
    "Reply with nothing but a JSON list of objects, each with a question and an answer: "
    '[{{"question": "...", "answer": "..."}}, ...]\n\n'
    "Passage:\n{text}"
)
"""The question-writing prompt asked of each piece of a document (:func:`_asks`)."""

GROUNDING_PROMPT = (
    "Verify whether the answer below is directly and accurately supported by the source passage. "
    "Reject any answer that contradicts the passage, adds facts not stated in the passage, or "
    "cannot be verified from the passage alone.\n\n"
    'Reply with nothing but a JSON object: {{"supported": true or false, "reason": "..."}}\n\n'
    "Source passage:\n{passage}\n\n"
    "Question: {question}\n"
    "Answer: {answer}"
)
"""The source-passage grounding verification prompt used for document Q&A generation."""

FILTER_TOKENS = 512
"""Default ``max_new_tokens`` per sampled answer in :func:`filter_prompts` (override with
``--max-new-tokens`` or ``--max-length`` for longer reasoning chains)."""
"""``data filter``'s answer bound: TRL's ``GRPOConfig.max_completion_length`` default."""

DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
"""Default OpenAI-compatible vLLM server base URL when ``--use-vllm`` is passed without ``--vllm-url``."""

VLLM_TIMEOUT_SECONDS = 600
"""Per-request HTTP timeout when generating calibration rollouts via a vLLM server."""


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
    prompts_file: str | Path | None = None,
    system_prompt: str | None = None,
    teacher: str | None = None,
    with_student: str | None = None,
    judge: str | None = None,
    rubric: str | None = None,
    eval_packs: Sequence[str] = (),
    mask_pii: bool = False,
    verify_grounding: bool = True,
    dedupe: bool = True,
    near_dup_threshold: float = 0.85,
    use_ocr: bool = False,
    allow_urls: bool = False,
    complete_fn: Callable[[Sequence[str], int], list[str]] | None = None,
    grounding_complete_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Write ``<out>/generated.jsonl`` and ``<out>/generation.json``; return the record.

    ``documents``: a document, a folder of them, or an opted-in URL read by
    ``data.documents.read_documents``, whose question-and-answer rows the model writes, in place
    of ``spec.prompts``; ``count``, the questions asked of each document
    (:data:`PAIRS_PER_DOCUMENT` when ``None``). When ``verify_grounding=True`` (the default for
    document Q&A), each generated ``(question, answer)`` pair is verified against its exact source
    chunk, near-duplicates are removed, and per-document chunk coverage is recorded in
    ``generation.json``. ``best_of`` (2 or more) with ``reward`` (the reward grammar,
    ``transform.reward``'s): the best of that many answers a prompt; ``pairs``, the best and the
    worst as a preference pair."""
    use_teacher_flow = documents is None and any(
        (
            prompts_file is not None,
            system_prompt is not None,
            teacher is not None,
            with_student is not None,
            judge is not None,
            rubric is not None,
            bool(eval_packs),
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
    if use_teacher_flow:
        return generate_teacher_dataset(
            out=out,
            source=source,
            spec=spec,
            prompts_file=prompts_file or (spec.prompts_file if spec is not None else None),
            system_prompt=(
                system_prompt
                if system_prompt is not None
                else (spec.system_prompt if spec is not None else None)
            ),
            teacher=teacher or (spec.teacher if spec is not None else None),
            with_student=with_student,
            judge=judge,
            rubric=rubric,
            eval_packs=eval_packs,
            mask_pii=mask_pii or (spec.mask_pii if spec is not None else False),
        )
    if spec is None and documents is None:
        raise DataRefusal("the spec names no prompts; list them, or give --documents")
    if documents is not None:
        unsupported_flags: list[str] = []
        if prompts_file is not None or (spec is not None and spec.prompts_file is not None):
            unsupported_flags.append("--prompts")
        if system_prompt is not None or (spec is not None and spec.system_prompt is not None):
            unsupported_flags.append("--system-prompt")
        if with_student is not None:
            unsupported_flags.append("--with-student")
        if rubric is not None:
            unsupported_flags.append("--rubric")
        if eval_packs:
            unsupported_flags.append("--eval-pack")
        if unsupported_flags:
            raise DataRefusal(
                f"{', '.join(unsupported_flags)} cannot be combined with --documents; "
                f"document Q&A generation uses a YAML spec or --teacher with optional --judge"
            )
        if spec is None and not (teacher and teacher.strip()) and complete_fn is None:
            raise DataRefusal(
                "--documents requires a generation spec YAML or --teacher SPEC "
                "(e.g. ollama/<model>, vllm://..., cli:claude, or openai/<model>)"
            )
    if spec is not None and documents is not None and spec.prompts:
        raise DataRefusal(
            "the spec names prompts and --documents names documents; ask one or the other"
        )
    if documents is None and spec is not None and not spec.prompts:
        raise DataRefusal("the spec names no prompts; list them, or give --documents")
    if count is not None and (documents is None or count < 1):
        raise DataRefusal(
            "--count is how many questions to write from each document: 1 or more, with "
            "--documents"
        )
    if (best_of > 1) != (reward is not None) or (pairs and best_of < 2):
        raise DataRefusal(
            "--best-of N (2 or more) and --reward SPEC go together: the reward picks the best "
            "of N answers (--pairs keeps the best and the worst as a pair)"
        )
    if best_of > 1 and ((spec is not None and spec.samples > 1) or documents is not None):
        raise DataRefusal(
            "--best-of asks each prompt N times and keeps one answer; it takes the spec's "
            "prompts with samples: 1"
        )
    asked, origins, doc_meta = _asks_with_meta(
        spec,
        documents,
        PAIRS_PER_DOCUMENT if count is None else count,
        use_ocr=use_ocr,
        allow_urls=allow_urls,
    )
    if reward is not None:  # refused before any model is loaded, as `train` refuses it
        from actuator.probes.reward import reward_problem, spec_problem

        problem = spec_problem(reward) or reward_problem(reward, asked)
        if problem is not None:
            raise DataRefusal(problem)
    effective_samples = spec.samples if spec is not None else 1
    effective_seed = spec.seed if spec is not None else 0
    effective_backend = (
        spec.backend
        if spec is not None
        else ("provider" if teacher else "custom")
    )
    effective_model = (
        (spec.model or spec.teacher or "")
        if spec is not None
        else (teacher or "custom")
    )
    effective_max_tokens = spec.max_new_tokens if spec is not None else DOCUMENT_TOKENS
    answers = best_of if best_of > 1 else effective_samples
    out = Path(out)
    final, partial = out / "generated.jsonl", out / "generated.jsonl.partial"
    if final.exists() or partial.exists():
        raise DataRefusal(f"{out}: already holds a generation; write a new one elsewhere")
    out.mkdir(parents=True, exist_ok=True)
    total = len(asked) * answers
    record: dict[str, Any] = {
        "schema": GENERATION_SCHEMA,
        "status": "partial",
        "source": source,
        "spec": (
            spec.model_dump(mode="json")
            if spec is not None
            else {"backend": effective_backend, "model": effective_model}
        ),
        **(
            {
                "documents": str(documents),
                "verify_grounding": bool(verify_grounding),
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
    _write(out, record)
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    batch = 1 if effective_backend in ("ollama", "provider", "api", "cli", "vllm", "custom") else DEFAULT_BATCH_SIZE
    kept: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in asked]
    doc_candidates: list[dict[str, Any]] = []
    grounded_kept = 0
    ungrounded_dropped = 0
    near_duplicates_dropped = 0

    def _build_completer() -> Callable[[Sequence[str], int], list[str]]:
        if complete_fn is not None:
            return complete_fn
        if teacher or (
            spec is not None
            and (spec.teacher or spec.backend in ("vllm", "cli", "api", "provider"))
        ):
            from actuator.eval.providers import complete_text, parse_provider_spec

            provider_spec = _resolve_teacher_spec(spec, teacher)
            provider_base_url = _resolve_teacher_base_url(spec, teacher, provider_spec)
            parsed = parse_provider_spec(provider_spec, base_url=provider_base_url)

            def _provider_complete(prompts: Sequence[str], _seed: int) -> list[str]:
                return [
                    complete_text(
                        parsed,
                        p,
                        temperature=0.0,
                        max_tokens=effective_max_tokens,
                        mask_pii=mask_pii,
                        required_capability="generation",
                    )
                    for p in prompts
                ]

            return _provider_complete
        if spec is None:
            raise DataRefusal(
                "generation requires a YAML spec or --teacher SPEC"
            )
        if spec.backend == "ollama":
            return _ollama(spec, disable_thinking=(documents is not None))
        return _transformers(
            spec,
            batch,
            asked,
            enable_thinking=(False if documents is not None else None),
        )

    try:
        complete = _build_completer()

        def _grade_grounding(passage: str, question: str, answer: str, seed: int) -> tuple[bool, str]:
            g_prompt = GROUNDING_PROMPT.format(
                passage=passage, question=question, answer=answer
            )
            if grounding_complete_fn is not None:
                raw_verdict = str(grounding_complete_fn(g_prompt))
            elif judge is not None:
                from actuator.eval.providers import complete_text

                raw_verdict = complete_text(
                    judge,
                    g_prompt,
                    temperature=0.0,
                    max_tokens=256,
                    mask_pii=mask_pii,
                    required_capability="generation",
                )
            else:
                raw_verdict = str(complete([g_prompt], seed)[0])
            return _parse_grounding_verdict(raw_verdict)

        with partial.open("w", encoding="utf-8") as stream:
            for sample in range(answers):
                seed = effective_seed + sample
                for start in range(0, len(asked), DEFAULT_BATCH_SIZE):
                    prompts = [row["prompt"] for row in asked[start : start + DEFAULT_BATCH_SIZE]]
                    for offset, text in enumerate(complete(prompts, seed)):
                        index = start + offset
                        provenance = {
                            "backend": effective_backend,
                            "model": effective_model,
                            "prompt_index": index,
                            "sample": sample,
                            "seed": seed,
                            "batch_size": batch,
                            **origins[index],
                        }
                        if best_of > 1:  # graded once every answer is in
                            kept[index].append((text, provenance))
                            continue
                        if documents is not None:
                            extracted = _questions(text)
                            if not extracted:
                                record["unread"] = record.get("unread", 0) + 1
                                continue
                            passage = str(asked[index].get("source_passage", ""))
                            for question, answer in extracted:
                                if verify_grounding:
                                    supported, g_reason = _grade_grounding(
                                        passage, question, answer, seed
                                    )
                                    if not supported:
                                        ungrounded_dropped += 1
                                        continue
                                    grounded_kept += 1
                                    row_prov = {
                                        **provenance,
                                        "grounded": True,
                                        **({"grounding_reason": g_reason} if g_reason else {}),
                                    }
                                else:
                                    row_prov = {**provenance, "grounded": False}
                                doc_candidates.append(_row(question, answer, row_prov))
                        else:
                            stream.write(
                                json.dumps(_row(asked[index]["prompt"], text, provenance)) + "\n"
                            )
                            record["rows"] += 1
                    stream.flush()
                    record["asked"] += len(prompts)
                    if documents is not None:
                        record["grounded_kept"] = grounded_kept
                        record["ungrounded_dropped"] = ungrounded_dropped
                    _write(out, record)
                    print(f"asked {record['asked']} of {total}", flush=True)
            if documents is not None and doc_candidates:
                if dedupe:
                    from actuator.data.quality import deduplicate_near_duplicates

                    final_doc_rows, near_duplicates_dropped, _ = deduplicate_near_duplicates(
                        doc_candidates, threshold=near_dup_threshold
                    )
                else:
                    final_doc_rows = doc_candidates
                for row in final_doc_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                record["rows"] = len(final_doc_rows)
                record["grounded_kept"] = grounded_kept
                record["ungrounded_dropped"] = ungrounded_dropped
                record["near_duplicates_dropped"] = near_duplicates_dropped
                record["coverage"] = _compute_document_coverage(doc_meta, final_doc_rows)
            elif documents is not None:
                record["coverage"] = _compute_document_coverage(doc_meta, ())
            if best_of > 1:
                for row in _best(asked, kept, str(reward), pairs=pairs):
                    stream.write(json.dumps(row) + "\n")
                    record["rows"] += 1
                if pairs:  # the prompts whose answers all scored alike: no pair
                    record["alike"] = len(asked) - record["rows"]
    except (OSError, ValueError, KeyError) as exc:
        record["reason"] = f"{type(exc).__name__}: {exc}"
        _write(out, record)
        raise DataRefusal(
            f"generation stopped after {record['rows']} rows ({record['reason']}); "
            f"{partial} is kept and is not a dataset"
        ) from None
    if not record["rows"]:  # on any path, an empty file is never a dataset
        if documents is not None:
            if ungrounded_dropped > 0 and grounded_kept == 0:
                why = (
                    f"all {ungrounded_dropped} generated Q&A pair(s) were rejected by "
                    f"source-passage grounding verification"
                )
                advice = (
                    "check that the model grounds answers in the source passage, or use a "
                    "stronger model/judge"
                )
            else:
                why = (
                    f"{record.get('unread', 0)} of {total} answers could not be read as the JSON "
                    f"list of questions and answers the prompt asks for"
                )
                advice = (
                    "try a model that answers in that form, or a larger max_new_tokens in the spec "
                    "if its answers were cut off"
                )
        else:  # --pairs: every other path writes a row for each answer, or each prompt
            why = (
                f"the answers to each of the {len(asked)} prompts all earned the same reward, "
                f"and a pair needs a better and a worse answer"
            )
            advice = (
                "try more answers a prompt (a larger --best-of), or prompts the model solves only "
                "sometimes (actuator data filter keeps those)"
            )
        record.update(
            status="empty",
            reason=f"{why}, so no rows were written",
            finished=datetime.now(UTC).isoformat(),
        )
        _write(out, record)
        raise DataRefusal(f"{record['reason']}: {advice}")
    partial.replace(final)
    record.update(status="complete", finished=datetime.now(UTC).isoformat())
    _write(out, record)
    return record


def _validate_pass_band(
    min_pass: float | None,
    max_pass: float | None,
    pass_threshold: float,
) -> None:
    """Validate pass-rate band bounds and threshold before loading weights."""
    if not isinstance(pass_threshold, (int, float)) or isinstance(pass_threshold, bool) or not math.isfinite(pass_threshold):
        raise DataRefusal(f"pass_threshold must be a finite number, not {pass_threshold!r}")
    if min_pass is not None:
        if isinstance(min_pass, bool) or not isinstance(min_pass, (int, float)) or not math.isfinite(min_pass):
            raise DataRefusal(f"--min-pass must be a finite number between 0.0 and 1.0, not {min_pass!r}")
        if not (0.0 <= min_pass <= 1.0):
            raise DataRefusal(f"--min-pass {min_pass} is out of range; expected a value between 0.0 and 1.0")
    if max_pass is not None:
        if isinstance(max_pass, bool) or not isinstance(max_pass, (int, float)) or not math.isfinite(max_pass):
            raise DataRefusal(f"--max-pass must be a finite number between 0.0 and 1.0, not {max_pass!r}")
        if not (0.0 <= max_pass <= 1.0):
            raise DataRefusal(f"--max-pass {max_pass} is out of range; expected a value between 0.0 and 1.0")
    if min_pass is not None and max_pass is not None and min_pass > max_pass:
        raise DataRefusal(
            f"--min-pass ({min_pass}) must not exceed --max-pass ({max_pass}); "
            "both bounds must satisfy 0.0 <= min_pass <= max_pass <= 1.0"
        )
    if min_pass == 1.0 and max_pass is None:
        raise DataRefusal(
            "--min-pass 1.0 leaves no prompts under the default upper bound (< 1.0); "
            "pass --max-pass 1.0 explicitly to include always-solved prompts"
        )
    if max_pass == 0.0 and min_pass is None:
        raise DataRefusal(
            "--max-pass 0.0 leaves no prompts under the default lower bound (> 0.0); "
            "pass --min-pass 0.0 explicitly to include never-solved prompts"
        )


def _as_finite_score(value: Any) -> float:
    """Normalize a single verifier/reward score to a finite float or ``math.nan``."""
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _grade_env(
    loaded_env: Any,
    rows: Sequence[Mapping[str, Any]],
    answers: Sequence[Sequence[str]],
) -> list[list[float]]:
    """Score grouped rollout completions with a loaded ``RolloutEnvironment``."""
    flat_rows = [dict(row) for row, group in zip(rows, answers, strict=True) for _ in group]
    flat_completions = [text for group in answers for text in group]
    flat_prompts = [row["prompt"] for row in flat_rows]
    columns = {
        key: [row.get(key) for row in flat_rows]
        for key in dict.fromkeys(key for row in flat_rows for key in row)
        if key not in ("prompt", "completion", "completion_ids")
    }

    reward_fn = loaded_env.reward_func() if callable(getattr(loaded_env, "reward_func", None)) else None
    raw_scores: Sequence[Any]
    if callable(reward_fn):
        raw_scores = reward_fn(
            completions=flat_completions,
            prompts=flat_prompts,
            **columns,
        )
    else:
        collected: list[float] = []
        for row, completion in zip(flat_rows, flat_completions, strict=True):
            state = loaded_env.reset(row)
            try:
                collected.append(_as_finite_score(loaded_env.score(state, completion, row)))
            finally:
                if callable(getattr(loaded_env, "close_episode", None)):
                    loaded_env.close_episode(state)
        raw_scores = collected

    if len(raw_scores) != len(flat_completions):
        raise DataRefusal(
            f"environment scorer returned {len(raw_scores)} scores for {len(flat_completions)} rollouts"
        )
    normalized = [_as_finite_score(score) for score in raw_scores]
    out: list[list[float]] = []
    start = 0
    for group in answers:
        out.append(normalized[start : start + len(group)])
        start += len(group)
    return out


def _combine_scores(
    reward_scores: list[list[float]] | None,
    env_scores: list[list[float]] | None,
) -> list[list[float]]:
    """Combine reward and environment score grids; any ``NaN`` stays unscored."""
    if reward_scores is None:
        assert env_scores is not None
        return env_scores
    if env_scores is None:
        return [[_as_finite_score(s) for s in group] for group in reward_scores]
    combined: list[list[float]] = []
    for r_group, e_group in zip(reward_scores, env_scores, strict=True):
        merged: list[float] = []
        for r_val, e_val in zip(r_group, e_group, strict=True):
            r_clean = _as_finite_score(r_val)
            e_clean = _as_finite_score(e_val)
            if math.isnan(r_clean) or math.isnan(e_clean):
                merged.append(math.nan)
            else:
                merged.append(min(r_clean, e_clean))
        combined.append(merged)
    return combined


def _hf_batched_generate_with_meta(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    quantization: str | None = None,
    on_prompt_done: Callable[[int, list[str], list[str | None]], None] | None = None,
) -> tuple[list[list[str]], list[list[str | None]]]:
    """Generate ``samples`` rollouts and finish reasons per prompt on local ``transformers``."""
    import torch
    from transformers import set_seed

    from actuator.adapters.inference.transformers import (
        GRPO_SAMPLING,
        NoRoom,
        _apply_chat_template,
        context,
        room,
    )
    from actuator.adapters.loading import loaders
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE
    from actuator.recipes.schema import hub_source

    effective_batch = batch_size or DEFAULT_BATCH_SIZE
    source, revision = hub_source(model)
    model_class, tokenizer_class = loaders(None, None)
    tokenizer = tokenizer_class.from_pretrained(source, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantized: dict[str, Any] = {}
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        quantized["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    try:
        loaded = model_class.from_pretrained(
            source, revision=revision, device_map="auto", dtype="auto", **quantized
        ).eval()
    except TypeError:
        loaded = model_class.from_pretrained(
            source, revision=revision, device_map="auto", torch_dtype="auto", **quantized
        ).eval()

    effort_clean = (
        str(reasoning_effort).strip()
        if reasoning_effort is not None and str(reasoning_effort).strip()
        else None
    )

    def encode(prompt: Any) -> list[int]:
        turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        extra: dict[str, Any] = {}
        if effort_clean is not None:
            extra["reasoning_effort"] = effort_clean
        try:
            encoded = _apply_chat_template(
                tokenizer,
                turns,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                **extra,
            )
        except TypeError:
            encoded = _apply_chat_template(
                tokenizer,
                turns,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )
        return list(encoded["input_ids"])

    encoded_ids = [encode(prompt) for prompt in prompts]
    if context(loaded.config) < float("inf"):
        full: list[tuple[int, str]] = []
        for prompt, ids in zip(prompts, encoded_ids, strict=True):
            if room(loaded.config, len(ids), 1) < 1:
                text = prompt[-1]["content"] if isinstance(prompt, list) else prompt
                full.append((len(ids), str(text)[-60:]))
        if full:
            length, ends = max(full)
            what = (
                f"Too long: {len(full)} of {len(prompts)} prompts; "
                f"the longest, which ends {ends!r},"
            )
            then = "shorten every such prompt, or use a model with a longer context"
            raise NoRoom(model, loaded.config, what, length, then)

    def _is_oom(exc: BaseException) -> bool:
        for oom_type in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        ):
            if oom_type is not None and isinstance(exc, oom_type):
                return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _clear_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    eos_ids: set[int] = set()
    raw_eos = getattr(loaded.config, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
    if isinstance(tokenizer.eos_token_id, int):
        eos_ids.add(tokenizer.eos_token_id)

    def _run_chunk(
        chunk_ids: list[list[int]], n_seqs: int, chunk_seed: int
    ) -> tuple[list[list[str]], list[list[str | None]]]:
        width = max(len(ids) for ids in chunk_ids)
        left = room(loaded.config, width, max_new_tokens)
        if left < max_new_tokens and len(chunk_ids) > 1:
            t_groups: list[list[str]] = []
            r_groups: list[list[str | None]] = []
            for offset, single in enumerate(chunk_ids):
                tg, rg = _run_chunk([single], n_seqs, chunk_seed + offset)
                t_groups.extend(tg)
                r_groups.extend(rg)
            return t_groups, r_groups
        if left < 1:
            return [[""] * n_seqs for _ in chunk_ids], [["length"] * n_seqs for _ in chunk_ids]
        inputs = tokenizer.pad(
            {"input_ids": chunk_ids}, padding=True, padding_side="left", return_tensors="pt"
        ).to(loaded.device)
        prompt_width = int(inputs["input_ids"].shape[1])
        set_seed(chunk_seed)
        with torch.inference_mode():
            output = loaded.generate(
                **inputs,
                max_new_tokens=left,
                num_return_sequences=n_seqs,
                pad_token_id=tokenizer.pad_token_id,
                **GRPO_SAMPLING,
            )
        gen_only = output[:, prompt_width:]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        pad_id = tokenizer.pad_token_id
        reasons: list[str | None] = []
        for row_idx in range(gen_only.shape[0]):
            seq = gen_only[row_idx].tolist()
            # Count generated non-pad tokens; hit length cap when full `left` tokens have no EOS.
            non_pad = [tok for tok in seq if pad_id is None or tok != pad_id]
            hit_eos = any(tok in eos_ids for tok in non_pad) if eos_ids else False
            reasons.append("length" if (len(non_pad) >= left and not hit_eos) else "stop")
        return (
            [decoded[i * n_seqs : (i + 1) * n_seqs] for i in range(len(chunk_ids))],
            [reasons[i * n_seqs : (i + 1) * n_seqs] for i in range(len(chunk_ids))],
        )

    answers: list[list[str]] = []
    finish_reasons: list[list[str | None]] = []
    cur_batch = max(1, min(effective_batch, len(encoded_ids)))
    cur_seq_chunk = samples
    idx = 0
    while idx < len(encoded_ids):
        chunk = encoded_ids[idx : idx + cur_batch]
        try:
            if cur_seq_chunk >= samples:
                chunk_answers, chunk_reasons = _run_chunk(chunk, samples, seed + idx)
            else:
                chunk_answers = [[] for _ in chunk]
                chunk_reasons = [[] for _ in chunk]
                remaining = samples
                part = 0
                while remaining > 0:
                    take = min(cur_seq_chunk, remaining)
                    partial_t, partial_r = _run_chunk(chunk, take, seed + idx * samples + part)
                    for target_t, added_t, target_r, added_r in zip(
                        chunk_answers, partial_t, chunk_reasons, partial_r, strict=True
                    ):
                        target_t.extend(added_t)
                        target_r.extend(added_r)
                    remaining -= take
                    part += 1
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            _clear_cache()
            if cur_batch > 1:
                cur_batch = max(1, cur_batch // 2)
                print(
                    f"out of memory during generation; retrying with batch size {cur_batch}",
                    flush=True,
                )
                continue
            if cur_seq_chunk > 1:
                cur_seq_chunk = max(1, cur_seq_chunk // 2)
                print(
                    f"out of memory during generation; retrying with {cur_seq_chunk} answers per call",
                    flush=True,
                )
                continue
            raise
        for offset, (ans_group, reason_group) in enumerate(
            zip(chunk_answers, chunk_reasons, strict=True)
        ):
            answers.append(ans_group)
            finish_reasons.append(reason_group)
            if on_prompt_done is not None:
                on_prompt_done(idx + offset, ans_group, reason_group)
        idx += len(chunk)
        print(f"answered {idx} of {len(encoded_ids)} prompts ({samples} samples each)", flush=True)
    return answers, finish_reasons


def _hf_batched_generate(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    quantization: str | None = None,
) -> list[list[str]]:
    """Generate ``samples`` rollouts per prompt using batched ``num_return_sequences=K`` with OOM
    halving; ``quantization: nf4`` loads the weights in 4 bits as the run trains them."""
    answers, _reasons = _hf_batched_generate_with_meta(
        model,
        prompts,
        samples=samples,
        max_new_tokens=max_new_tokens,
        seed=seed,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        batch_size=batch_size,
        quantization=quantization,
    )
    return answers


def _vllm_endpoint(vllm_url: str | None) -> tuple[str, bool]:
    """Normalize a vLLM base URL into ``(endpoint_url, is_chat_completions)``."""
    base = (vllm_url or DEFAULT_VLLM_URL).strip().rstrip("/")
    if not base:
        base = DEFAULT_VLLM_URL
    if base.endswith("/v1/chat/completions"):
        return base, True
    if base.endswith("/v1/completions"):
        return base, False
    if base.endswith("/v1"):
        return f"{base}/chat/completions", True
    return f"{base}/v1/chat/completions", True


def _vllm_batched_generate_with_meta(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    vllm_url: str | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
    on_prompt_done: Callable[[int, list[str], list[str | None]], None] | None = None,
) -> tuple[list[list[str]], list[list[str | None]]]:
    """Generate ``samples`` rollouts and ``finish_reason`` flags per prompt via vLLM HTTP."""
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    endpoint, is_chat = _vllm_endpoint(vllm_url)
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    send_thinking = enable_thinking is not None and is_chat
    effort_clean = (
        str(reasoning_effort).strip()
        if reasoning_effort is not None and str(reasoning_effort).strip()
        else None
    )

    def _post(body: Mapping[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=VLLM_TIMEOUT_SECONDS) as resp:
            return json.load(resp)

    def _request_one(index_and_prompt: tuple[int, Any]) -> tuple[list[str], list[str | None]]:
        nonlocal send_thinking
        idx, prompt = index_and_prompt
        if is_chat:
            turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
            body: dict[str, Any] = {
                "model": model,
                "messages": turns,
                "n": samples,
                "max_tokens": max_new_tokens,
                "temperature": 1.0,
                "top_p": 1.0,
                "seed": seed + idx,
            }
            if send_thinking:
                body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
            if effort_clean is not None:
                body["reasoning_effort"] = effort_clean
        else:
            prompt_text = (
                "\n".join(
                    f"{turn.get('role', 'user')}: {turn.get('content', '')}"
                    for turn in prompt
                    if isinstance(turn, Mapping)
                )
                if isinstance(prompt, list)
                else str(prompt)
            )
            body = {
                "model": model,
                "prompt": prompt_text,
                "n": samples,
                "max_tokens": max_new_tokens,
                "temperature": 1.0,
                "top_p": 1.0,
                "seed": seed + idx,
            }
            if effort_clean is not None:
                body["reasoning_effort"] = effort_clean
        try:
            payload = _post(body)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and "chat_template_kwargs" in body:
                send_thinking = False
                body.pop("chat_template_kwargs", None)
                try:
                    payload = _post(body)
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as retry_exc:
                    raise DataRefusal(
                        f"vLLM request to {endpoint} failed: {type(retry_exc).__name__}: {retry_exc}"
                    ) from retry_exc
            else:
                raise DataRefusal(
                    f"vLLM request to {endpoint} failed with HTTP {exc.code}: {exc.reason}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise DataRefusal(
                f"vLLM request to {endpoint} failed: {type(exc).__name__}: {exc}"
            ) from exc

        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != samples:
            got = len(choices) if isinstance(choices, list) else 0
            raise DataRefusal(
                f"vLLM endpoint {endpoint} returned {got} completions for prompt {idx}, expected {samples}"
            )
        ordered = sorted(
            enumerate(choices),
            key=lambda item: item[1].get("index", item[0]) if isinstance(item[1], Mapping) else item[0],
        )
        texts: list[str] = []
        reasons: list[str | None] = []
        for _, choice in ordered:
            if not isinstance(choice, Mapping):
                texts.append("")
                reasons.append(None)
                continue
            raw_reason = choice.get("finish_reason")
            reasons.append(str(raw_reason) if raw_reason is not None else None)
            if is_chat:
                message = choice.get("message")
                content = message.get("content") if isinstance(message, Mapping) else None
                if content is None:
                    content = choice.get("text") or ""
                texts.append(str(content))
            else:
                texts.append(str(choice.get("text") or ""))
        return texts, reasons

    workers = max(1, min(batch_size or DEFAULT_BATCH_SIZE, len(prompts)))
    answers: list[list[str]] = [[] for _ in prompts]
    finish_reasons: list[list[str | None]] = [[] for _ in prompts]
    if workers == 1:
        for idx, prompt in enumerate(prompts):
            texts, reasons = _request_one((idx, prompt))
            answers[idx] = texts
            finish_reasons[idx] = reasons
            if on_prompt_done is not None:
                on_prompt_done(idx, texts, reasons)
            print(
                f"answered {idx + 1} of {len(prompts)} prompts ({samples} samples each)",
                flush=True,
            )
        return answers, finish_reasons

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_request_one, (idx, prompt)): idx for idx, prompt in enumerate(prompts)
        }
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            texts, reasons = future.result()
            answers[idx] = texts
            finish_reasons[idx] = reasons
            if on_prompt_done is not None:
                on_prompt_done(idx, texts, reasons)
            completed += 1
            if completed % workers == 0 or completed == len(prompts):
                print(
                    f"answered {completed} of {len(prompts)} prompts ({samples} samples each)",
                    flush=True,
                )
    return answers, finish_reasons


def _vllm_batched_generate(
    model: str,
    prompts: Sequence[Any],
    *,
    samples: int,
    max_new_tokens: int,
    seed: int,
    vllm_url: str | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    batch_size: int | None = None,
) -> list[list[str]]:
    """Generate ``samples`` rollouts per prompt via a vLLM OpenAI-compatible HTTP server."""
    answers, _reasons = _vllm_batched_generate_with_meta(
        model,
        prompts,
        samples=samples,
        max_new_tokens=max_new_tokens,
        seed=seed,
        vllm_url=vllm_url,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        batch_size=batch_size,
    )
    return answers


_FILTER_STAGES = frozenset({"all", "generate", "grade"})


def _filter_row_identities(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str], str]:
    """Compute stable ``(prompt_ids, prompt_hashes, dataset_fingerprint)`` for filter staging."""
    raw_ids = [
        str(row.get("prompt_id") or row.get("id") or "").strip()
        for row in rows
    ]
    use_raw = bool(raw_ids) and all(raw_ids) and len(set(raw_ids)) == len(raw_ids)
    prompt_ids = raw_ids if use_raw else [f"row_{idx:05d}" for idx in range(len(rows))]
    prompt_hashes = [
        hashlib.sha256(
            json.dumps(row.get("prompt"), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()
        for row in rows
    ]
    fp_payload = json.dumps(
        list(zip(prompt_ids, prompt_hashes, strict=True)),
        ensure_ascii=False,
    ).encode("utf-8")
    return prompt_ids, prompt_hashes, hashlib.sha256(fp_payload).hexdigest()


_REQUIRED_FILTER_MANIFEST_KEYS: tuple[str, ...] = (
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


def _validate_filter_manifest_complete(
    manifest: Mapping[str, Any], manifest_path: Path
) -> None:
    """Require a complete, well-typed ``filter_manifest.json`` before reusing staged rollouts."""
    missing = [k for k in _REQUIRED_FILTER_MANIFEST_KEYS if k not in manifest]
    if missing:
        raise DataRefusal(
            f"{manifest_path}: incomplete staging manifest (missing {', '.join(missing)}). "
            "Remove stale cache files or use a fresh --work-dir."
        )
    for str_key in ("model", "model_source", "dataset_fingerprint"):
        if not isinstance(manifest.get(str_key), str) or not str(manifest.get(str_key)).strip():
            raise DataRefusal(
                f"{manifest_path}: invalid or empty {str_key!r} in staging manifest. "
                "Use a fresh --work-dir."
            )
    for int_key in ("samples", "max_new_tokens", "seed"):
        val = manifest.get(int_key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise DataRefusal(
                f"{manifest_path}: invalid {int_key!r}={val!r} in staging manifest. "
                "Use a fresh --work-dir."
            )
    for float_key in ("temperature", "top_p"):
        val = manifest.get(float_key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise DataRefusal(
                f"{manifest_path}: invalid {float_key!r}={val!r} in staging manifest. "
                "Use a fresh --work-dir."
            )


def _load_filter_jsonl_cache(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Load a resumable filter staging JSONL file strictly via :func:`iter_jsonl_lines`.

    Inspects raw bytes first:
    - Every complete newline-terminated line is decoded and validated via :func:`iter_jsonl_lines`,
      raising :class:`DataRefusal` loudly on any invalid UTF-8 or malformed complete record.
    - When raw bytes do NOT end with ``b"\\n"``, first tries decoding the trailing slice after the
      last ``b"\\n"`` as UTF-8 and parsing with :func:`json.loads`. If it parses as a valid JSON
      object (``dict``), preserves the record and appends ``b"\\n"`` to repair the file cleanly.
      ONLY discards the trailing slice (setting ``needs_repair=True``) when it is undecodable
      UTF-8 or invalid/truncated JSON.
    """
    from actuator.data.jsonl import iter_jsonl_lines

    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out, False
    raw = path.read_bytes()
    if not raw:
        return out, False

    needs_repair = False
    trailing_bytes = b""
    if not raw.endswith(b"\n"):
        last_nl = raw.rfind(b"\n")
        complete_bytes = raw[: last_nl + 1] if last_nl != -1 else b""
        trailing_bytes = raw[last_nl + 1 :] if last_nl != -1 else raw
    else:
        complete_bytes = raw

    try:
        text = complete_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataRefusal(
            f"{path}: invalid UTF-8 in completed staging records: {exc}"
        ) from exc

    for pos, line in enumerate(iter_jsonl_lines(text)):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DataRefusal(
                f"{path}: corrupted staging record at line {pos + 1}: {exc}"
            ) from exc
        if isinstance(obj, dict):
            pid = str(obj.get("prompt_id") or "").strip()
            if pid:
                out[pid] = obj

    if not raw.endswith(b"\n"):
        preserved_tail: dict[str, Any] | None = None
        if trailing_bytes.strip():
            try:
                parsed_tail = json.loads(trailing_bytes.decode("utf-8").strip())
            except (UnicodeDecodeError, ValueError):
                parsed_tail = None
            if isinstance(parsed_tail, dict):
                preserved_tail = parsed_tail
        if preserved_tail is not None:
            pid = str(preserved_tail.get("prompt_id") or "").strip()
            if pid:
                out[pid] = preserved_tail
            with path.open("ab") as repair_fh:
                repair_fh.write(b"\n")
            needs_repair = False
        else:
            needs_repair = True

    return out, needs_repair


def _split_model_revision(spec: str) -> tuple[str, str | None]:
    """Split a model spec into canonical ``(source, revision)`` without loading torch."""
    from actuator.recipes.schema import hub_source

    try:
        return hub_source(spec)
    except ActuatorRefusal as exc:
        raise DataRefusal(str(exc)) from exc


def _reward_spec_fingerprint(reward_spec: str | None) -> dict[str, Any] | None:
    """Build a content-addressed fingerprint for ``reward_spec`` (hashing file-backed scripts)."""
    if not reward_spec:
        return None
    from actuator.probes.reward import _entries, _file_entry

    try:
        entries = _entries(reward_spec)
    except ValueError:
        return {"spec": reward_spec, "entries": []}

    fingerprints: list[dict[str, Any]] = []
    for entry, weight in entries:
        found = _file_entry(entry)
        if found is not None:
            resolved_path = found[0].expanduser().resolve()
            try:
                file_sha = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
            except OSError:
                file_sha = None
            fingerprints.append(
                {
                    "entry": entry,
                    "weight": weight,
                    "file": str(resolved_path),
                    "function": found[1],
                    "file_sha256": file_sha,
                }
            )
        else:
            fingerprints.append({"entry": entry, "weight": weight})
    return {"spec": reward_spec, "entries": fingerprints}


def _callable_cache_identity(fn: Any) -> tuple[str | None, bool]:
    """Return ``(deterministic_identity, cacheable)`` for a runtime Python callable.

    Unidentified runtime callables (lambdas, closures, nested local functions, partials,
    bound methods, stateful callable objects, or functions without an on-disk source file)
    return ``(None, False)`` so grade-cache reuse is disabled cleanly.
    """
    if fn is None:
        return "", True
    # Only cache pure top-level module functions with an on-disk source file and no closure;
    # bound C builtins (e.g. dict.get), bound methods, partials, lambdas, and callable objects
    # can hold mutable state and therefore disable grade-cache reuse cleanly.
    if inspect.isfunction(fn):
        name = getattr(fn, "__name__", "")
        qualname = getattr(fn, "__qualname__", "")
        if name == "<lambda>" or "<lambda>" in qualname or "<locals>" in qualname:
            return None, False
        if getattr(fn, "__closure__", None):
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
        return f"func:{getattr(fn, '__module__', '')}.{qualname}@{src_sha}", True
    return None, False


def _extract_judge_cache_config(
    answer_judge: Any,
    judge_reasoning_effort: str | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Extract deterministic judge config for cache keying, or ``(None, False)`` if uncacheable."""
    if answer_judge is None:
        return None, True
    j_cfg = getattr(answer_judge, "config", None)
    j_model = getattr(answer_judge, "model_name", None)
    if j_cfg is not None and j_model is not None:
        complete_fn = getattr(answer_judge, "complete_fn", None)
        complete_id, complete_ok = _callable_cache_identity(complete_fn)
        if not complete_ok:
            return None, False
        eff_effort = (
            judge_reasoning_effort
            if judge_reasoning_effort is not None
            else getattr(j_cfg, "reasoning_effort", None)
        )
        cfg_dict: dict[str, Any] = {
            "provider": str(getattr(j_cfg, "provider_kind", "") or ""),
            "cli_id": getattr(j_cfg, "cli_id", None),
            "model": str(j_model or getattr(j_cfg, "model", "") or ""),
            "api_base": str(getattr(j_cfg, "base_url", "") or ""),
            "reasoning_effort": eff_effort,
            "mask_pii": bool(getattr(j_cfg, "mask_pii", False)),
            "timeout": float(getattr(j_cfg, "timeout", 0.0) or 0.0),
            "max_tokens": int(getattr(j_cfg, "max_tokens", 0) or 0),
            "temperature": float(getattr(j_cfg, "temperature", 0.0) or 0.0),
            "raw_spec": str(getattr(j_cfg, "raw_spec", "") or ""),
        }
        if complete_id:
            cfg_dict["complete_fn"] = complete_id
        return cfg_dict, True
    j_id, j_ok = _callable_cache_identity(answer_judge)
    if not j_ok:
        return None, False
    return {"callable": j_id}, True


def _filter_grade_cache_key(
    *,
    prompt_sha256: str,
    completions: Sequence[str],
    finish_reasons: Sequence[str | None],
    row: Mapping[str, Any],
    reward_spec: str | None,
    env_spec: str | None,
    answer_judge_key: str = "",
    judge_reasoning_effort: str | None = None,
    scorer_key: str = "",
    judge_config: Mapping[str, Any] | None = None,
    answer_judge: Any = None,
    scorer: Any = None,
) -> str | None:
    """Bind a cached grade record to prompt, completions, references, verifier file contents, and judge config.

    Returns ``None`` (disabling grade-cache reuse) whenever an unidentified runtime Python
    callable (lambda, closure, local function, partial, or stateful object) is supplied as
    ``scorer`` or ``answer_judge`` / ``answer_judge.complete_fn``.
    """
    eff_scorer_key = scorer_key
    if scorer is not None:
        scorer_id, scorer_ok = _callable_cache_identity(scorer)
        if not scorer_ok:
            return None
        eff_scorer_key = scorer_id or scorer_key

    extracted_judge_cfg: dict[str, Any] | None = None
    if answer_judge is not None:
        extracted_judge_cfg, judge_ok = _extract_judge_cache_config(
            answer_judge, judge_reasoning_effort
        )
        if not judge_ok:
            return None

    eff_judge_cfg: dict[str, Any] = dict(extracted_judge_cfg or {})
    if isinstance(judge_config, Mapping):
        for k, v in judge_config.items():
            if k != "api_key":
                eff_judge_cfg[str(k)] = v

    ref_fields = {k: v for k, v in row.items() if k != "prompt"}
    payload = {
        "prompt_sha256": prompt_sha256,
        "completions": list(completions),
        "finish_reasons": list(finish_reasons),
        "reference": ref_fields,
        "reward": _reward_spec_fingerprint(reward_spec),
        "env": env_spec,
        "answer_judge": answer_judge_key,
        "judge_config": eff_judge_cfg or None,
        "judge_reasoning_effort": judge_reasoning_effort,
        "scorer": eff_scorer_key,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _rewrite_filter_jsonl_cache(path: Path, records: Mapping[str, Mapping[str, Any]]) -> None:
    """Atomically rewrite a repaired JSONL staging cache so subsequent appends start on a fresh line."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records.values()),
        encoding="utf-8",
    )
    tmp.replace(path)


def _normalize_custom_generator_output(
    raw_groups: Sequence[Sequence[Any]],
    n_prompts: int,
    samples: int,
) -> tuple[list[list[str]], list[list[str | None]]]:
    if len(raw_groups) != n_prompts or any(len(group) != samples for group in raw_groups):
        raise DataRefusal(
            f"custom generator must return {n_prompts} groups of {samples} answers"
        )
    texts: list[list[str]] = []
    reasons: list[list[str | None]] = []
    for group in raw_groups:
        g_t: list[str] = []
        g_r: list[str | None] = []
        for item in group:
            if isinstance(item, Mapping):
                g_t.append(str(item.get("text") or ""))
                raw_r = item.get("finish_reason")
                g_r.append(str(raw_r) if raw_r is not None else None)
            else:
                g_t.append(str(item))
                g_r.append(None)
        texts.append(g_t)
        reasons.append(g_r)
    return texts, reasons


def filter_prompts(
    data: str | Path,
    *,
    model: str | None = None,
    reward: str | None = None,
    env: str | None = None,
    samples: int = 8,
    out: str | Path | None = None,
    min_pass: float | None = None,
    max_pass: float | None = None,
    pass_threshold: float = 0.5,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    max_new_tokens: int | None = None,
    max_length: int | None = None,
    seed: int = 0,
    use_vllm: bool = False,
    vllm_url: str | None = None,
    batch_size: int | None = None,
    quantization: str | None = None,
    work_dir: str | Path | None = None,
    stage: str = "all",
    answer_judge: Any = None,
    judge_reasoning_effort: str | None = None,
    judge_params_b: float | None = None,
    policy_params_b: float | None = None,
    generator: Callable[[Sequence[Any], int, int], list[list[Any]]] | None = None,
    scorer: Callable[[Sequence[Mapping[str, Any]], Sequence[Sequence[str]]], list[list[float]]]
    | None = None,
) -> dict[str, Any]:
    """Keep the rows of ``data`` that ``model`` can learn from, with optional 2-phase resume.

    Supports both single-pass filtering (``stage="all"``, default) and checkpointed 2-phase
    sequential filtering via ``work_dir`` + ``stage="generate"`` / ``stage="grade"`` so a large
    policy model and a large independent judge never share GPU VRAM at the same time and any
    preempted run resumes cleanly from ``<work_dir>/raw_rollouts.jsonl`` and
    ``<work_dir>/graded_prompts.jsonl`` (parsed strictly via :func:`iter_jsonl_lines`).

    Forwards ``reasoning_effort``, ``finish_reason == "length"`` truncation flags, and
    ``answer_judge`` (validated against ``model`` for anti-same-family and judge-size safety
    before generating or grading) into reward scoring.
    """
    from actuator.data.rows import validate
    from actuator.probes.reward import reward_problem, spec_problem

    stage_norm = str(stage or "all").strip().lower()
    if stage_norm not in _FILTER_STAGES:
        raise DataRefusal(
            f"--stage {stage!r} is not valid; choose one of: all, generate, grade"
        )
    if stage_norm in ("generate", "grade") and work_dir is None:
        raise DataRefusal(
            f"--stage {stage_norm} requires --work-dir DIR to store and resume staged rollouts"
        )
    if stage_norm in ("all", "grade") and out is None:
        raise DataRefusal(f"--stage {stage_norm} requires --out FILE")

    if samples < 2:
        raise DataRefusal(
            f"--samples {samples}: it takes at least 2 answers a prompt to see whether they differ"
        )
    _validate_pass_band(min_pass, max_pass, pass_threshold)

    cap_tokens = (
        max_new_tokens
        if max_new_tokens is not None
        else (max_length if max_length is not None else FILTER_TOKENS)
    )
    recorded_max_length = max_length if max_length is not None else cap_tokens
    if cap_tokens < 1 or recorded_max_length < 1:
        raise DataRefusal("--max-new-tokens / --max-length must be at least 1")
    if batch_size is not None and batch_size < 1:
        raise DataRefusal(f"--batch-size must be at least 1, not {batch_size}")

    reward_spec = reward.strip() if isinstance(reward, str) and reward.strip() else None
    env_spec = env.strip() if isinstance(env, str) and env.strip() else None
    if stage_norm in ("all", "grade") and scorer is None and reward_spec is None and env_spec is None:
        raise DataRefusal("give --reward SPEC or --env SPEC (or both) to score each answer")

    work_path = Path(work_dir).expanduser() if work_dir is not None else None
    manifest_path = (work_path / "filter_manifest.json") if work_path is not None else None
    raw_cache_path = (work_path / "raw_rollouts.jsonl") if work_path is not None else None
    graded_cache_path = (work_path / "graded_prompts.jsonl") if work_path is not None else None

    existing_manifest: dict[str, Any] | None = None
    if manifest_path is not None and manifest_path.is_file():
        try:
            loaded_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise DataRefusal(f"{manifest_path}: invalid JSON manifest: {exc}") from exc
        if not isinstance(loaded_m, dict):
            raise DataRefusal(
                f"{manifest_path}: invalid staging manifest (expected JSON object, got "
                f"{type(loaded_m).__name__}). Use a fresh --work-dir."
            )
        _validate_filter_manifest_complete(loaded_m, manifest_path)
        existing_manifest = loaded_m

    existing_rollout_files: list[Path] = []
    if work_path is not None:
        for candidate_cache in (raw_cache_path, work_path / "generations.jsonl"):
            if (
                candidate_cache is not None
                and candidate_cache.is_file()
                and candidate_cache.stat().st_size > 0
            ):
                existing_rollout_files.append(candidate_cache)

    effort_clean = (
        str(reasoning_effort).strip()
        if reasoning_effort is not None and str(reasoning_effort).strip()
        else None
    )
    judge_effort_clean = (
        str(judge_reasoning_effort).strip()
        if judge_reasoning_effort is not None and str(judge_reasoning_effort).strip()
        else None
    )
    gen_temperature = 1.0
    gen_top_p = 1.0

    supplied_model = model.strip() if isinstance(model, str) and model.strip() else ""
    if stage_norm == "grade":
        if existing_manifest is None:
            raise DataRefusal(
                f"{manifest_path}: missing generation manifest required for --stage grade. "
                f"Run `actuator data filter --stage generate --work-dir {work_path} ...` first."
            )
        manifest_model = str(existing_manifest.get("model") or "").strip()
        if not manifest_model:
            raise DataRefusal(
                f"{manifest_path}: generation manifest has no recorded policy model; "
                "cannot validate judge safety or grade cached rollouts."
            )
        manifest_src, manifest_rev = _split_model_revision(manifest_model)
        if existing_manifest.get("model_source"):
            manifest_src = str(existing_manifest["model_source"])
        if "revision" in existing_manifest:
            manifest_rev = existing_manifest.get("revision")
        if supplied_model:
            sup_src, sup_rev = _split_model_revision(supplied_model)
            if (sup_src, sup_rev) != (manifest_src, manifest_rev):
                raise DataRefusal(
                    f"{work_path}: --model {supplied_model!r} disagrees with the generation "
                    f"manifest policy {manifest_model!r}. Drop --model (the graded policy is "
                    "derived from the generation manifest) or use a fresh --work-dir."
                )
        effective_model = manifest_model
        model_source, model_revision = manifest_src, manifest_rev
    else:
        effective_model = (
            supplied_model
            if supplied_model
            else (
                str(existing_manifest.get("model") or "").strip()
                if existing_manifest is not None
                else ""
            )
        )
        if not effective_model:
            raise DataRefusal(f"--stage {stage_norm} requires --model MODEL")
        model_source, model_revision = _split_model_revision(effective_model)

    # Resolve & preflight-validate answer_judge before any generation or weight loading.
    resolved_answer_judge: Any = None
    answer_judge_key = ""
    if answer_judge is not None:
        if isinstance(answer_judge, str):
            spec_str = answer_judge.strip()
            if spec_str:
                from actuator.probes.verifiers.answer_judge import connect_answer_judge

                resolved_answer_judge = connect_answer_judge(
                    spec_str,
                    policy_model=effective_model,
                    judge_params_b=judge_params_b,
                    policy_params_b=policy_params_b,
                    reasoning_effort=judge_effort_clean,
                )
                answer_judge_key = (
                    f"{resolved_answer_judge.model_name}@"
                    f"{resolved_answer_judge.config.base_url or resolved_answer_judge.config.provider_kind}"
                )
        else:
            # Validate already-constructed AnswerEquivalenceJudge against policy_model when present.
            j_model = getattr(answer_judge, "model_name", None)
            if j_model:
                from actuator.eval.providers import validate_judge_against_policy

                validate_judge_against_policy(
                    str(j_model),
                    effective_model,
                    judge_params_b=judge_params_b,
                    policy_params_b=policy_params_b,
                    allow_smaller_judge=bool(getattr(answer_judge, "allow_smaller_judge", False)),
                    context="data filter answer judging",
                )
                j_cfg = getattr(answer_judge, "config", None)
                j_ep = getattr(j_cfg, "base_url", "") or getattr(j_cfg, "provider_kind", "")
                answer_judge_key = f"{j_model}@{j_ep}" if j_ep else str(j_model)
            else:
                answer_judge_key = (
                    f"{getattr(answer_judge, '__module__', '')}."
                    f"{getattr(answer_judge, '__qualname__', getattr(answer_judge, '__name__', type(answer_judge).__name__))}"
                )
            resolved_answer_judge = answer_judge
    if judge_effort_clean is None and resolved_answer_judge is not None:
        j_cfg = getattr(resolved_answer_judge, "config", None)
        cfg_eff = getattr(j_cfg, "reasoning_effort", None)
        if cfg_eff is not None and str(cfg_eff).strip():
            judge_effort_clean = str(cfg_eff).strip()

    rows = validate(data)
    if any(not isinstance(row.get("prompt"), str | list) for row in rows.rows):
        raise DataRefusal(f"{data}: every row needs a prompt for the model to answer")

    prompt_ids, prompt_hashes, dataset_fingerprint = _filter_row_identities(rows.rows)

    if stage_norm in ("all", "generate") and existing_rollout_files and existing_manifest is None:
        names = ", ".join(p.name for p in existing_rollout_files)
        raise DataRefusal(
            f"{work_path}: found existing cached rollout file(s) ({names}) without "
            f"{manifest_path.name if manifest_path is not None else 'filter_manifest.json'}. "
            f"Refusing to attribute orphan cached rollouts to policy {effective_model!r}; "
            "remove the stale files or use a fresh --work-dir."
        )

    if existing_manifest is not None:
        prev_fp = str(existing_manifest["dataset_fingerprint"])
        if prev_fp != dataset_fingerprint:
            raise DataRefusal(
                f"{work_path}: staging manifest matches a different dataset "
                f"(expected fingerprint {prev_fp[:12]}, got {dataset_fingerprint[:12]}). "
                "Use a fresh --work-dir for a new dataset."
            )
        prev_samples = int(existing_manifest["samples"])
        if prev_samples != samples:
            raise DataRefusal(
                f"{work_path}: staging manifest recorded samples={prev_samples}, "
                f"but --samples={samples} was requested. Match --samples or use a new --work-dir."
            )
        if stage_norm in ("all", "generate"):
            mismatches: list[str] = []
            prev_model = str(existing_manifest["model"]).strip()
            prev_src = str(existing_manifest["model_source"])
            prev_rev = existing_manifest["revision"]
            if (prev_src, prev_rev) != (model_source, model_revision):
                mismatches.append(
                    f"model/revision (manifest={prev_model!r}, requested={effective_model!r})"
                )
            for field_name, expected_val in (
                ("max_new_tokens", cap_tokens),
                ("enable_thinking", enable_thinking),
                ("reasoning_effort", effort_clean),
                ("temperature", gen_temperature),
                ("top_p", gen_top_p),
                ("seed", seed),
            ):
                if existing_manifest[field_name] != expected_val:
                    mismatches.append(
                        f"{field_name} (manifest={existing_manifest[field_name]!r}, requested={expected_val!r})"
                    )
            if mismatches:
                raise DataRefusal(
                    f"{work_path}: staging manifest generation provenance mismatch: "
                    + "; ".join(mismatches)
                    + ". Match the original generation settings or use a fresh --work-dir."
                )

    if stage_norm in ("all", "grade") and scorer is None and reward_spec is not None:
        problem = spec_problem(reward_spec) or reward_problem(reward_spec, rows.rows)
        if problem is not None:
            raise DataRefusal(problem)

    target: Path | None = Path(out) if out is not None else None
    staged: Path | None = target.with_name(target.name + ".partial") if target is not None else None
    if stage_norm in ("all", "grade") and target is not None and staged is not None:
        if target.exists() or staged.exists():
            raise DataRefusal(f"{target} already exists; write the kept rows to a new file")

    loaded_env: Any = None
    if stage_norm in ("all", "grade") and scorer is None and env_spec is not None:
        from actuator.probes.envs import load_environment

        try:
            loaded_env = load_environment(env_spec)
        except ActuatorRefusal as exc:
            raise DataRefusal(str(exc)) from exc

    try:
        prompts = [row["prompt"] for row in rows.rows]
        answers: list[list[str]] = [[] for _ in prompts]
        finish_reasons: list[list[str | None]] = [[] for _ in prompts]
        cached_raw_count = 0
        generated_raw_count = 0

        if work_path is not None:
            assert manifest_path is not None and raw_cache_path is not None
            work_path.mkdir(parents=True, exist_ok=True)
            raw_cache, raw_needs_repair = _load_filter_jsonl_cache(raw_cache_path)
            if existing_manifest is None and stage_norm in ("all", "generate"):
                manifest_payload = {
                    "schema": FILTER_SCHEMA,
                    "source": str(data),
                    "model": effective_model,
                    "model_source": model_source,
                    "revision": model_revision,
                    "samples": samples,
                    "temperature": gen_temperature,
                    "top_p": gen_top_p,
                    "total_rows": len(rows.rows),
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": effort_clean,
                    "max_new_tokens": cap_tokens,
                    "max_length": recorded_max_length,
                    "seed": seed,
                    "dataset_fingerprint": dataset_fingerprint,
                }
                tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
                tmp_manifest.write_text(
                    json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
                )
                tmp_manifest.replace(manifest_path)

            todo_indices: list[int] = []
            for idx, (pid, phash) in enumerate(zip(prompt_ids, prompt_hashes, strict=True)):
                rec = raw_cache.get(pid)
                rec_samples = rec.get("samples") if isinstance(rec, Mapping) else None
                if (
                    isinstance(rec, Mapping)
                    and rec.get("prompt_sha256") == phash
                    and isinstance(rec_samples, list)
                    and len(rec_samples) == samples
                ):
                    answers[idx] = [str(s.get("text") or "") for s in rec_samples]
                    finish_reasons[idx] = [
                        (str(s.get("finish_reason")) if s.get("finish_reason") is not None else None)
                        for s in rec_samples
                    ]
                    cached_raw_count += 1
                else:
                    todo_indices.append(idx)

            if raw_needs_repair and stage_norm in ("all", "generate"):
                _rewrite_filter_jsonl_cache(raw_cache_path, raw_cache)
                raw_needs_repair = False

            if stage_norm == "grade":
                if todo_indices:
                    raise DataRefusal(
                        f"{raw_cache_path}: missing cached rollouts for {len(todo_indices)} of "
                        f"{len(rows.rows)} prompt(s). Run `actuator data filter --stage generate "
                        f"--work-dir {work_path} ...` first."
                    )
            elif todo_indices:
                todo_prompts = [prompts[i] for i in todo_indices]
                with raw_cache_path.open("a", encoding="utf-8") as raw_fh:
                    def _append_raw(local_pos: int, texts: list[str], reasons: list[str | None]) -> None:
                        orig_idx = todo_indices[local_pos]
                        rec_obj = {
                            "prompt_id": prompt_ids[orig_idx],
                            "row_index": orig_idx,
                            "prompt_sha256": prompt_hashes[orig_idx],
                            "samples": [
                                {"text": t, "finish_reason": r}
                                for t, r in zip(texts, reasons, strict=True)
                            ],
                        }
                        raw_fh.write(json.dumps(rec_obj, ensure_ascii=False) + "\n")
                        raw_fh.flush()

                    if generator is not None:
                        gen_texts, gen_reasons = _normalize_custom_generator_output(
                            generator(todo_prompts, samples, seed),
                            len(todo_prompts),
                            samples,
                        )
                        for local_pos, (t_grp, r_grp) in enumerate(
                            zip(gen_texts, gen_reasons, strict=True)
                        ):
                            _append_raw(local_pos, t_grp, r_grp)
                    elif use_vllm or vllm_url:
                        gen_texts, gen_reasons = _vllm_batched_generate_with_meta(
                            effective_model,
                            todo_prompts,
                            samples=samples,
                            max_new_tokens=cap_tokens,
                            seed=seed,
                            vllm_url=vllm_url,
                            enable_thinking=enable_thinking,
                            reasoning_effort=effort_clean,
                            batch_size=batch_size,
                            on_prompt_done=_append_raw,
                        )
                    else:
                        gen_texts, gen_reasons = _hf_batched_generate_with_meta(
                            effective_model,
                            todo_prompts,
                            samples=samples,
                            max_new_tokens=cap_tokens,
                            seed=seed,
                            enable_thinking=enable_thinking,
                            reasoning_effort=effort_clean,
                            batch_size=batch_size,
                            quantization=quantization,
                            on_prompt_done=_append_raw,
                        )

                for local_pos, orig_idx in enumerate(todo_indices):
                    answers[orig_idx] = gen_texts[local_pos]
                    finish_reasons[orig_idx] = gen_reasons[local_pos]
                generated_raw_count = len(todo_indices)

            if stage_norm == "generate":
                return {
                    "schema": FILTER_SCHEMA,
                    "status": "generated",
                    "stage": "generate",
                    "source": str(data),
                    "model_id": effective_model,
                    "model": effective_model,
                    "work_dir": str(work_path),
                    "raw_rollouts_path": str(raw_cache_path),
                    "samples": samples,
                    "max_length": recorded_max_length,
                    "max_new_tokens": cap_tokens,
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": effort_clean,
                    "seed": seed,
                    "total_rows": len(rows.rows),
                    "cached_rows": cached_raw_count,
                    "generated_rows": generated_raw_count,
                    "dataset_fingerprint": dataset_fingerprint,
                }
        else:
            if generator is not None:
                answers, finish_reasons = _normalize_custom_generator_output(
                    generator(prompts, samples, seed),
                    len(prompts),
                    samples,
                )
            elif use_vllm or vllm_url:
                answers, finish_reasons = _vllm_batched_generate_with_meta(
                    effective_model,
                    prompts,
                    samples=samples,
                    max_new_tokens=cap_tokens,
                    seed=seed,
                    vllm_url=vllm_url,
                    enable_thinking=enable_thinking,
                    reasoning_effort=effort_clean,
                    batch_size=batch_size,
                )
            else:
                answers, finish_reasons = _hf_batched_generate_with_meta(
                    effective_model,
                    prompts,
                    samples=samples,
                    max_new_tokens=cap_tokens,
                    seed=seed,
                    enable_thinking=enable_thinking,
                    reasoning_effort=effort_clean,
                    batch_size=batch_size,
                    quantization=quantization,
                )
            generated_raw_count = len(prompts)

        # Grading stage (resumable when work_dir is set).
        def _score_subset(sub_indices: Sequence[int]) -> list[list[float]]:
            sub_rows = [rows.rows[i] for i in sub_indices]
            sub_answers = [answers[i] for i in sub_indices]
            sub_reasons = [finish_reasons[i] for i in sub_indices]
            if scorer is not None:
                return [
                    [_as_finite_score(score) for score in group]
                    for group in scorer(sub_rows, sub_answers)
                ]
            reward_scores = (
                _grade(
                    reward_spec,
                    sub_rows,
                    sub_answers,
                    chat=True,
                    finish_reasons=sub_reasons,
                    answer_judge=resolved_answer_judge,
                )
                if reward_spec is not None
                else None
            )
            env_scores = (
                _grade_env(loaded_env, sub_rows, sub_answers)
                if loaded_env is not None
                else None
            )
            return _combine_scores(reward_scores, env_scores)

        rewards: list[list[float]] = [[] for _ in rows.rows]
        cached_graded_count = 0
        newly_graded_count = 0
        scorer_key = (
            f"{getattr(scorer, '__module__', '')}."
            f"{getattr(scorer, '__qualname__', getattr(scorer, '__name__', type(scorer).__name__))}"
            if scorer is not None
            else ""
        )
        if work_path is not None:
            assert graded_cache_path is not None
            graded_cache, graded_needs_repair = _load_filter_jsonl_cache(graded_cache_path)
            if graded_needs_repair:
                _rewrite_filter_jsonl_cache(graded_cache_path, graded_cache)
                graded_needs_repair = False
            grade_keys: list[str | None] = [
                _filter_grade_cache_key(
                    prompt_sha256=phash,
                    completions=answers[idx],
                    finish_reasons=finish_reasons[idx],
                    row=rows.rows[idx],
                    reward_spec=reward_spec,
                    env_spec=env_spec,
                    answer_judge_key=answer_judge_key,
                    judge_reasoning_effort=judge_effort_clean,
                    scorer_key=scorer_key,
                    answer_judge=resolved_answer_judge,
                    scorer=scorer,
                )
                for idx, phash in enumerate(prompt_hashes)
            ]
            todo_grade: list[int] = []
            for idx, (pid, phash) in enumerate(zip(prompt_ids, prompt_hashes, strict=True)):
                gkey = grade_keys[idx]
                rec = graded_cache.get(pid) if gkey is not None else None
                rec_scores = rec.get("scores") if isinstance(rec, Mapping) else None
                if (
                    gkey is not None
                    and isinstance(rec, Mapping)
                    and rec.get("grade_key") == gkey
                    and rec.get("prompt_sha256") == phash
                    and rec.get("reward") == reward_spec
                    and rec.get("env") == env_spec
                    and rec.get("answer_judge") == answer_judge_key
                    and rec.get("judge_reasoning_effort") == judge_effort_clean
                    and isinstance(rec_scores, list)
                    and len(rec_scores) == samples
                ):
                    rewards[idx] = [_as_finite_score(s) for s in rec_scores]
                    cached_graded_count += 1
                else:
                    todo_grade.append(idx)

            if todo_grade:
                cacheable_todo = [i for i in todo_grade if grade_keys[i] is not None]
                uncacheable_todo = [i for i in todo_grade if grade_keys[i] is None]
                if cacheable_todo:
                    with graded_cache_path.open("a", encoding="utf-8") as graded_fh:
                        for orig_idx in cacheable_todo:
                            scored_group = _score_subset([orig_idx])[0]
                            rewards[orig_idx] = scored_group
                            rec_obj = {
                                "prompt_id": prompt_ids[orig_idx],
                                "row_index": orig_idx,
                                "prompt_sha256": prompt_hashes[orig_idx],
                                "grade_key": grade_keys[orig_idx],
                                "reward": reward_spec,
                                "env": env_spec,
                                "answer_judge": answer_judge_key,
                                "judge_reasoning_effort": judge_effort_clean,
                                "scores": [
                                    (float(s) if math.isfinite(s) else None) for s in scored_group
                                ],
                            }
                            graded_fh.write(json.dumps(rec_obj, ensure_ascii=False) + "\n")
                            graded_fh.flush()
                for orig_idx in uncacheable_todo:
                    rewards[orig_idx] = _score_subset([orig_idx])[0]
                newly_graded_count = len(todo_grade)
        else:
            rewards = _score_subset(list(range(len(rows.rows))))
            newly_graded_count = len(rows.rows)
    finally:
        if loaded_env is not None and callable(getattr(loaded_env, "close", None)):
            loaded_env.close()

    if len(rewards) != len(rows.rows):
        raise DataRefusal(
            f"scorer returned {len(rewards)} score groups for {len(rows.rows)} rows"
        )

    assert target is not None and staged is not None
    pass_count_histogram: dict[str, int] = {str(k): 0 for k in range(samples + 1)}
    kept: list[dict[str, Any]] = []
    dropped_all_fail = 0
    dropped_all_pass = 0
    dropped_out_of_band = 0
    dropped_unscored = 0
    zero_solve_count = 0
    always_solve_count = 0
    all_alike_count = 0
    alike_at_one = 0  # every answer scored 1 (the variance rule's always solved)
    alike_at_zero = 0  # every answer scored 0 (its never solved)
    eps = 1e-12
    banded = min_pass is not None or max_pass is not None

    for row, scores in zip(rows.rows, rewards, strict=True):
        valid_scores = [score for score in scores if math.isfinite(score)]
        valid_count = len(valid_scores)
        if valid_count == 0:
            dropped_unscored += 1
            continue
        passes = sum(1 for score in valid_scores if score >= pass_threshold)
        pass_rate = passes / valid_count
        bucket = str(passes)
        pass_count_histogram[bucket] = pass_count_histogram.get(bucket, 0) + 1
        if passes == 0:
            zero_solve_count += 1
        if passes == valid_count:
            always_solve_count += 1
        alike = len(set(valid_scores)) == 1
        if alike:
            all_alike_count += 1
            if valid_scores[0] >= 1.0 - eps:
                alike_at_one += 1
            elif valid_scores[0] <= eps:
                alike_at_zero += 1

        if banded:
            low_ok = (pass_rate > 0.0) if min_pass is None else (pass_rate + eps >= min_pass)
            high_ok = (pass_rate < 1.0) if max_pass is None else (pass_rate - eps <= max_pass)
            keep = low_ok and high_ok
        else:
            keep = not alike
        if keep:
            kept.append(row)
        elif passes == 0:
            dropped_all_fail += 1
        elif passes == valid_count:
            dropped_all_pass += 1
        else:
            dropped_out_of_band += 1

    total_rows = len(rows.rows)
    scored_rows = total_rows - dropped_unscored
    pass_rate_summary = {
        "zero_solve_fraction": (zero_solve_count / scored_rows) if scored_rows else 0.0,
        "calibrated_fraction": (len(kept) / scored_rows) if scored_rows else 0.0,
        "always_solve_fraction": (always_solve_count / scored_rows) if scored_rows else 0.0,
    }
    record: dict[str, Any] = {
        "schema": FILTER_SCHEMA,
        "status": "complete" if kept else "empty",
        "stage": stage_norm,
        "rule": "band" if banded else "variance",
        "source": str(data),
        "model_id": effective_model,
        "model": effective_model,
        "max_length": recorded_max_length,
        "max_new_tokens": cap_tokens,
        "enable_thinking": enable_thinking,
        **({"reasoning_effort": effort_clean} if effort_clean is not None else {}),
        **({"work_dir": str(work_path)} if work_path is not None else {}),
        **({"answer_judge": answer_judge_key} if answer_judge_key else {}),
        "samples": samples,
        "min_pass": min_pass,
        "max_pass": max_pass,
        "pass_threshold": pass_threshold,
        "reward": reward_spec,
        "env": env_spec,
        "seed": seed,
        "total_rows": total_rows,
        "kept_rows": len(kept),
        "cached_rollout_rows": cached_raw_count,
        "generated_rollout_rows": generated_raw_count,
        "cached_graded_rows": cached_graded_count,
        "newly_graded_rows": newly_graded_count,
        "dropped_all_fail": dropped_all_fail,
        "dropped_all_pass": dropped_all_pass,
        "dropped_out_of_band": dropped_out_of_band,
        "dropped_unscored": dropped_unscored,
        "pass_count_histogram": pass_count_histogram,
        "pass_rate_summary": pass_rate_summary,
        "kept": len(kept),
        "of": total_rows,
        "all_alike": all_alike_count,
        # The band rule counts by passes; the variance rule as 0.2.5 did: answers all scored 1, 0.
        "always_solved": always_solve_count if banded else alike_at_one,
        "never_solved": zero_solve_count if banded else alike_at_zero,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    filter_record(target).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    if not kept:
        if banded:
            low = "above 0" if min_pass is None else f"at least {min_pass:g}"
            high = "below 1" if max_pass is None else f"at most {max_pass:g}"
            why = (
                f"0 of {total_rows} prompts were solved at a rate {low} and {high} "
                f"(never solved {dropped_all_fail}, always solved {dropped_all_pass}, outside "
                f"the band {dropped_out_of_band}, not scored {dropped_unscored})"
            )
        else:
            why = (
                f"0 of {total_rows} prompts got answers that scored differently: every answer "
                f"to each prompt earned the same reward (all 1 on {alike_at_one}, all 0 on "
                f"{alike_at_zero}, all alike at another reward on "
                f"{all_alike_count - alike_at_one - alike_at_zero}, not scored {dropped_unscored})"
            )
        raise DataRefusal(
            f"{why}, so nothing was written to {target}; the counts are in "
            f"{filter_record(target)}"
        )
    staged.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    staged.replace(target)
    return record


filter_by_pass_rate = filter_prompts


def _filter_from_spec(spec_file: str) -> int:
    """``python -m actuator.data.generate SPEC.json``: :func:`filter_prompts` with the spec's
    arguments, in a process of its own (a run's example choice, ``pipeline._filter_examples``),
    its outcome written to the spec's ``outcome`` file: ``{"record": ...}``, or ``{"refused":
    message}`` for a refusal."""
    from actuator.errors import ActuatorRefusal, plain_error, refusal_record

    spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
    outcome_file = Path(spec.pop("outcome"))
    try:
        record = filter_prompts(spec.pop("data"), **spec)
    except ActuatorRefusal as exc:
        refused, failure = str(exc), exc
    except Exception as exc:  # a failure the user can fix, in the CLI's own words
        refused, failure = plain_error(exc), exc
        if refused is None:  # Actuator's own defect: the traceback, and the parent says so
            raise
    else:
        outcome_file.write_text(json.dumps({"record": record}), encoding="utf-8")
        return 0
    outcome = {
        "refused": refused,
        "refusal": refusal_record(failure),
        "data": isinstance(failure, DataRefusal),
    }
    outcome_file.write_text(json.dumps(outcome), encoding="utf-8")
    return 2


def filter_record(out: str | Path) -> Path:
    """Where :func:`filter_prompts` records what it kept: beside the kept rows ``out``, named
    after them (``kept.jsonl.filter.json``), as ``generation.json`` sits beside
    ``generated.jsonl``."""
    return Path(f"{out}.filter.json")


def _asks(
    spec: GenerateSpec, documents: str | Path | None, count: int = PAIRS_PER_DOCUMENT
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """What the model is asked (``prompt`` and any other columns), and each ask's provenance
    beyond the sample: the spec's prompts, or one question-writing prompt per piece of each
    document, the ``count`` questions of a document shared among its pieces."""
    asked, origins, _ = _asks_with_meta(spec, documents, count)
    return asked, origins


def _asks_with_meta(
    spec: GenerateSpec | None,
    documents: str | Path | None,
    count: int = PAIRS_PER_DOCUMENT,
    *,
    use_ocr: bool = False,
    allow_urls: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Build prompts, provenance origins, and per-document chunk metadata."""
    if documents is None:
        assert spec is not None
        asked = [
            dict(entry) if isinstance(entry, dict) else {"prompt": entry} for entry in spec.prompts
        ]
        return asked, [{} for _ in asked], {}
    from actuator.data.documents import read_documents

    asked: list[dict[str, Any]] = []
    origins: list[dict[str, Any]] = []
    doc_meta: dict[int, dict[str, Any]] = {}
    for number, (doc_name, text) in enumerate(
        read_documents(documents, use_ocr=use_ocr, allow_urls=allow_urls)
    ):
        pieces = _pieces(text)
        doc_meta[number] = {
            "document": number,
            "name": doc_name,
            "total_chunks": len(pieces),
        }
        for piece_number, piece in enumerate(pieces):
            share = max(1, count // len(pieces))
            asked.append(
                {
                    "prompt": QUESTIONS.format(pairs=share, text=piece),
                    "source_passage": piece,
                }
            )
            origins.append(
                {
                    "document": number,
                    "document_name": doc_name,
                    "piece": piece_number,
                }
            )
    if not asked:
        raise DataRefusal(f"{documents}: no text was found to write questions from")
    return asked, origins, doc_meta


_JSON_OBJ = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```|(\{[\s\S]*\})")


def _parse_grounding_verdict(text: str) -> tuple[bool, str]:
    """Parse a grounding grader's JSON or plain-text response into ``(supported, reason)``.

    Fails closed (returns ``False``) when the response cannot be parsed.
    """
    cleaned = _strip_thinking(text)
    candidates = [cleaned, *(a or b for a, b in _JSON_OBJ.findall(cleaned))]
    for cand in candidates:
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
                    lower = val.strip().lower()
                    if lower in ("true", "yes", "supported", "pass"):
                        return True, reason
                    if lower in ("false", "no", "unsupported", "fail"):
                        return False, reason
            if "verdict" in parsed:
                lower = str(parsed["verdict"]).strip().lower()
                if lower in ("supported", "pass", "yes", "true"):
                    return True, reason
                if lower in ("unsupported", "fail", "no", "false"):
                    return False, reason
    lowered = cleaned.strip().lower()
    kv_match = re.match(
        r"^(?:supported|verdict)\s*[:=]\s*(true|false|yes|no|supported|unsupported)\b",
        lowered,
    )
    if kv_match:
        token = kv_match.group(1)
        if token in ("true", "yes", "supported"):
            return True, ""
        return False, ""
    if re.match(r"^(?:yes|supported|true)\s*(?:[.!]\s*)?$", lowered):
        return True, ""
    if re.match(r"^(?:no|unsupported|false)\s*(?:[.!]\s*)?$", lowered):
        return False, ""
    return False, "unparseable_grounding_verdict"


def _compute_document_coverage(
    doc_meta: Mapping[int, Mapping[str, Any]],
    kept_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-document and overall chunk coverage from final kept Q&A rows."""
    covered_by_doc: dict[int, set[int]] = {doc_idx: set() for doc_idx in doc_meta}
    for row in kept_rows:
        prov = row.get("provenance")
        if not isinstance(prov, Mapping):
            continue
        doc_idx = prov.get("document")
        piece_idx = prov.get("piece")
        if isinstance(doc_idx, int) and isinstance(piece_idx, int) and doc_idx in covered_by_doc:
            covered_by_doc[doc_idx].add(piece_idx)

    per_doc: list[dict[str, Any]] = []
    total_chunks_all = 0
    covered_chunks_all = 0
    for doc_idx in sorted(doc_meta):
        info = doc_meta[doc_idx]
        total_c = int(info.get("total_chunks", 0))
        cov_c = len(covered_by_doc.get(doc_idx, set()))
        ratio = round(cov_c / total_c, 4) if total_c > 0 else 0.0
        total_chunks_all += total_c
        covered_chunks_all += cov_c
        per_doc.append(
            {
                "document": doc_idx,
                "name": str(info.get("name", f"document-{doc_idx}")),
                "total_chunks": total_c,
                "covered_chunks": cov_c,
                "coverage_ratio": ratio,
            }
        )
    overall_ratio = round(covered_chunks_all / total_chunks_all, 4) if total_chunks_all > 0 else 0.0
    return {
        "total_documents": len(per_doc),
        "total_chunks": total_chunks_all,
        "covered_chunks": covered_chunks_all,
        "coverage_ratio": overall_ratio,
        "documents": per_doc,
    }


def _pieces(text: str) -> list[str]:
    """One document's text in pieces of about :data:`CHUNK_CHARACTERS` characters, whole
    paragraphs packed together, each piece after the first starting with the last three
    sentences of the one before (synthetic-data-kit's ``split_into_chunks``, reimplemented)."""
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


_JSON = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```|(\[[\s\S]*\])")
_THINK = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    """Drop ``<think>...</think>`` blocks and orphaned ``... </think>`` prefixes (emitted when a
    chat template pre-opens ``<think>`` inside the prompt) before extracting JSON arrays."""
    without_blocks = _THINK.sub("", text)
    matches = list(_THINK_CLOSE.finditer(without_blocks))
    if matches:
        return without_blocks[matches[-1].end() :].strip()
    return without_blocks.strip()


def _questions(text: str) -> list[tuple[str, str]]:
    """The question-and-answer pairs in one answer to :data:`QUESTIONS`: the JSON list, bare or
    in a code fence (synthetic-data-kit's ``extract_json_from_text`` rule); none when it holds
    no such list, and the pairs whose question or answer is empty left out."""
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
                (str(item["question"]).strip(), str(item["answer"]).strip())
                for item in items
                if isinstance(item, dict)
                and str(item.get("question", "")).strip()
                and str(item.get("answer", "")).strip()
            ]
    return []


def _row(prompt: Any, answer: str, provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prompt": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}],
        "completion": [{"role": "assistant", "content": answer}],
        "provenance": dict(provenance),
    }


def _reward_needs_trl(reward: str) -> bool:
    for item in reward.split(","):
        entry = item.split("=", 1)[0].strip()
        if entry.startswith(("trl:", "rm:")):
            return True
    return False


@dataclass
class _FilterTrainerState:
    """Minimal ``TrainerState``-compatible stub for zero-torch reward callables."""

    global_step: int = 0
    epoch: float | None = 0.0
    max_steps: int = 0
    num_train_epochs: int = 0
    log_history: list[Any] = field(default_factory=list)
    is_local_process_zero: bool = True
    is_world_process_zero: bool = True


def _grade(
    reward: str,
    rows: Sequence[Mapping[str, Any]],
    answers: Sequence[Sequence[str]],
    *,
    chat: bool,
    finish_reasons: Sequence[Sequence[str | None]] | None = None,
    answer_judge: Any = None,
) -> list[list[float]]:
    """Each row's answers graded by ``reward`` as GRPO grades a group.

    Runs zero-torch pure Python for stdlib verifiers, environments, probe packs, LLM judges,
    and user reward files — forwarding runtime ``group_ids``, ``truncated``, ``finish_reasons``,
    ``answer_judge``, and ``trainer_state`` (strictly overriding dataset columns) — and
    delegates to :func:`actuator.adapters.trl.measure.grade` with the same runtime context
    when ``trl:`` or ``rm:`` entries require TRL/PyTorch. Rows where every reward returns
    ``None`` or non-finite yield ``float("nan")`` (unscored), never ``0.0``.
    """
    flat_rows: list[dict[str, Any]] = []
    flat_texts: list[str] = []
    flat_group_ids: list[int] = []
    flat_reasons: list[str | None] = []
    for row_idx, (row, group) in enumerate(zip(rows, answers, strict=True)):
        reason_group = (
            finish_reasons[row_idx]
            if finish_reasons is not None and row_idx < len(finish_reasons)
            else [None] * len(group)
        )
        for text, reason in zip(group, reason_group, strict=True):
            flat_rows.append(dict(row))
            flat_texts.append(text)
            flat_group_ids.append(row_idx)
            flat_reasons.append(reason)

    if not flat_rows:
        return [[] for _ in answers]

    truncated_flags = [
        str(reason or "").strip().lower() == "length" for reason in flat_reasons
    ]

    if _reward_needs_trl(reward):
        from actuator.adapters.trl.measure import grade

        plan = {"rows": flat_rows, "shape": "prompt-only"}
        measured: dict[str, Any] = {
            "completions": flat_texts,
            "completion_ids": [[] for _ in flat_rows],
            "chat": chat,
            "group_ids": flat_group_ids,
            "finish_reasons": flat_reasons,
            "truncated": truncated_flags,
        }
        if answer_judge is not None:
            measured["answer_judge"] = answer_judge
        scores = grade(reward, plan, measured, nan_on_unscored=True)
        out, start = [], 0
        for group in answers:
            out.append(scores[start : start + len(group)])
            start += len(group)
        return out

    import asyncio
    import inspect

    from actuator.probes.reward import reward_functions

    if chat:
        from actuator.data.rows import conversational

        flat_rows = [conversational(row, "prompt-only") for row in flat_rows]

    funcs, weights = reward_functions(reward, flat_rows)
    prompts = [row["prompt"] for row in flat_rows]
    is_conv = (
        isinstance(prompts[0], list)
        and bool(prompts[0])
        and isinstance(prompts[0][0], Mapping)
        and "role" in prompts[0][0]
    )
    completions: list[Any] = (
        [[{"role": "assistant", "content": text}] for text in flat_texts]
        if is_conv
        else list(flat_texts)
    )
    reserved_runtime = frozenset(
        {
            "prompt",
            "prompts",
            "completion",
            "completions",
            "completion_ids",
            "group_id",
            "group_ids",
            "finish_reason",
            "finish_reasons",
            "truncated",
            "answer_judge",
            "trainer_state",
        }
    )
    columns = {
        key: [row.get(key) for row in flat_rows]
        for key in dict.fromkeys(key for row in flat_rows for key in row)
        if key not in reserved_runtime
    }
    extra_ctx: dict[str, Any] = {
        "group_ids": flat_group_ids,
        "group_id": flat_group_ids,
        "finish_reasons": flat_reasons,
        "finish_reason": flat_reasons,
        "truncated": truncated_flags,
        "completion_ids": [[] for _ in flat_rows],
        "trainer_state": _FilterTrainerState(),
        "log_extra": lambda *a, **kw: None,
        "log_metric": lambda *a, **kw: None,
    }
    if answer_judge is not None:
        extra_ctx["answer_judge"] = answer_judge

    totals = [0.0] * len(flat_rows)
    valid_counts = [0] * len(flat_rows)
    for func, weight in zip(funcs, weights or [1.0] * len(funcs), strict=True):
        call_kwargs: dict[str, Any] = dict(columns)
        try:
            sig = inspect.signature(func)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for key, val in extra_ctx.items():
                if accepts_kwargs or key in sig.parameters:
                    call_kwargs[key] = val
                else:
                    call_kwargs.pop(key, None)
            if not accepts_kwargs:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            call_kwargs.update(extra_ctx)
        raw_scores = func(
            prompts=prompts,
            completions=completions,
            **call_kwargs,
        )
        if inspect.isawaitable(raw_scores):
            raw_scores = asyncio.run(raw_scores)
        for index, score in enumerate(raw_scores):
            if score is None:
                continue
            numeric = float(score)
            if not math.isfinite(numeric):
                continue
            totals[index] += float(weight) * numeric
            valid_counts[index] += 1

    final_scores = [
        totals[i] if valid_counts[i] > 0 else float("nan")
        for i in range(len(flat_rows))
    ]
    out: list[list[float]] = []
    start = 0
    for group in answers:
        out.append(final_scores[start : start + len(group)])
        start += len(group)
    return out


def _best(
    asked: Sequence[Mapping[str, Any]],
    kept: Sequence[Sequence[tuple[str, dict[str, Any]]]],
    reward: str,
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    """Each prompt's best answer by ``reward`` (the first of equals), as an SFT row; with
    ``pairs`` its best and worst as a preference row, a prompt whose answers all scored alike
    left out."""
    rewards = _grade(reward, asked, [[text for text, _ in group] for group in kept], chat=True)
    rows = []
    for row, group, scores in zip(asked, kept, rewards, strict=True):
        finite_indices = [i for i, s in enumerate(scores) if math.isfinite(s)]
        if not finite_indices:
            continue
        best = max(finite_indices, key=lambda i: (scores[i], -i))
        provenance = {**group[best][1], "reward": scores[best], "best_of": len(group)}
        if not pairs:
            rows.append(_row(row["prompt"], group[best][0], provenance))
            continue
        worst = min(finite_indices, key=lambda i: (scores[i], i))
        if scores[best] == scores[worst]:
            continue
        prompt = row["prompt"]
        rows.append(
            {
                "prompt": prompt
                if isinstance(prompt, list)
                else [{"role": "user", "content": prompt}],
                "chosen": [{"role": "assistant", "content": group[best][0]}],
                "rejected": [{"role": "assistant", "content": group[worst][0]}],
                "provenance": {
                    **provenance,
                    "rejected_sample": group[worst][1]["sample"],
                    "rejected_reward": scores[worst],
                },
            }
        )
    return rows


def _write(out: Path, record: dict[str, Any]) -> None:
    (out / "generation.json").write_text(json.dumps(record, indent=1) + "\n")


def _ollama(
    spec: GenerateSpec, *, disable_thinking: bool = False
) -> Callable[[Sequence[str], int], list[str]]:
    """``complete(prompts, seed)`` as the transformers backend's: one ``/api/chat`` request
    per prompt, each at ``seed``. When ``disable_thinking`` is true, passes top-level
    ``"think": false`` so reasoning models emit JSON directly, falling back cleanly once on HTTP
    400 for non-thinking models or older Ollama servers that reject the field."""
    url = spec.endpoint.rstrip("/") + "/api/chat"
    send_think = bool(disable_thinking)

    def _post(body: Mapping[str, Any]) -> str:
        request = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            return json.load(response)["message"]["content"]

    def one(prompt: str, seed: int) -> str:
        nonlocal send_think
        body: dict[str, Any] = {
            "model": spec.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"seed": seed, "num_predict": spec.max_new_tokens},
        }
        if send_think:
            body["think"] = False
            try:
                return _post(body)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    raise
                send_think = False
                body.pop("think", None)
        return _post(body)

    def complete(prompts: Sequence[str], seed: int) -> list[str]:
        return [one(prompt, seed) for prompt in prompts]

    return complete


def _transformers(
    spec: GenerateSpec,
    batch: int,
    asked: list[dict[str, Any]],
    *,
    enable_thinking: bool | None = None,
) -> Callable[[Sequence[str], int], list[str]]:
    from actuator.adapters.inference.transformers import chat_completer

    prompts = [row["prompt"] for row in asked]
    return chat_completer(
        spec.model,
        spec.max_new_tokens,
        prompts,
        batch_size=batch,
        enable_thinking=enable_thinking,
    )


def _resolve_text_or_file(value: str | None, *, label: str) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise DataRefusal(f"{label} file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise DataRefusal(f"{label} file {path} is empty")
        return text
    return raw


def load_prompt_rows(prompts_file: str | Path) -> list[dict[str, Any]]:
    """Read prompt rows from JSONL, JSON, CSV, or plain-text (one prompt per line)."""
    path = Path(prompts_file).expanduser()
    if not path.is_file():
        raise DataRefusal(f"--prompts file not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    raw_rows: list[Mapping[str, Any]] = []
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for lineno, line in iter_jsonl_lines_numbered(text):
            stripped = line.strip()
            try:
                obj = json.loads(stripped)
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
        raw_rows.extend(csv.DictReader(text.splitlines()))
    else:
        for line in text.splitlines():
            cleaned = line.strip()
            if cleaned:
                raw_rows.append({"prompt": cleaned})

    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_rows):
        prompt_val = (
            rec.get("prompt")
            or rec.get("question")
            or rec.get("text")
            or rec.get("Goal")
            or ""
        )
        if isinstance(prompt_val, list):
            prompt_str = "\n".join(
                str(turn.get("content", ""))
                for turn in prompt_val
                if isinstance(turn, Mapping)
            ).strip()
        else:
            prompt_str = str(prompt_val).strip()
        if not prompt_str:
            continue
        row = dict(rec)
        row["prompt"] = prompt_str
        row.setdefault("id", f"prompt-{idx}")
        out.append(row)
    if not out:
        raise DataRefusal(f"{path}: contains no non-empty prompts")
    return out


def _resolve_eval_pack_prompts(eval_spec: str) -> list[str]:
    """Load prompts from a built-in eval pack, lm-eval spec, behavioral pack, or local file."""
    from actuator.eval.behavioral import load_behavioral_pack
    from actuator.eval.spec import prompts_for

    with contextlib.suppress(Exception):
        items = list(prompts_for(eval_spec))
        if items:
            return items
    pack = load_behavioral_pack(eval_spec)
    return [row.prompt for row in pack.rows]


def _find_contaminated_indices(
    asked: Sequence[Mapping[str, Any]],
    eval_packs: Sequence[str],
    *,
    source: str,
) -> tuple[dict[int, str], dict[str, dict[str, Any]]]:
    """Run Tulu-3 8-gram contamination filtering against every declared eval pack."""
    from actuator.data.rows import _covered

    contaminated: dict[int, str] = {}
    reports: dict[str, dict[str, Any]] = {}
    prompt_rows = [{"prompt": str(row["prompt"])} for row in asked]
    for eval_spec in eval_packs:
        cleaned = str(eval_spec).strip()
        if not cleaned:
            continue
        eval_prompts = _resolve_eval_pack_prompts(cleaned)
        report = _covered(source, "prompt-only", prompt_rows, eval_prompts)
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
    if spec.backend == "ollama":
        host = spec.endpoint.rstrip("/")
        return (
            f"ollama://{host}/{spec.model}"
            if host != "http://localhost:11434"
            else f"ollama/{spec.model}"
        )
    if spec.backend == "vllm":
        host = spec.endpoint.rstrip("/")
        return (
            f"vllm://{host}#{spec.model}"
            if host != "http://localhost:11434"
            else f"vllm/{spec.model}"
        )
    if spec.backend == "cli":
        return spec.model if spec.model.startswith("cli:") else f"cli:{spec.model}"
    if spec.backend in ("api", "provider"):
        return spec.model
    return spec.model


def _resolve_teacher_base_url(
    spec: GenerateSpec | None,
    teacher: str | None,
    teacher_spec: str,
) -> str | None:
    """Propagate an explicit ``spec.endpoint`` into API/provider resolution verbatim."""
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


def generate_teacher_dataset(
    *,
    out: str | Path,
    source: str = "cli",
    spec: GenerateSpec | None = None,
    prompts_file: str | Path | None = None,
    prompts: Sequence[str | Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
    teacher: str | None = None,
    with_student: str | None = None,
    judge: str | None = None,
    rubric: str | None = None,
    eval_packs: Sequence[str] = (),
    mask_pii: bool = False,
    max_new_tokens: int | None = None,
    temperature: float = 0.0,
    seed: int = 0,
    teacher_complete_fn: Callable[[str, str | None], str] | None = None,
    student_complete_fn: Callable[[Sequence[str], int], list[str]] | None = None,
    judge_complete_fn: Callable[[str], str] | None = None,
    pairwise_complete_fn: Callable[[Sequence[Mapping[str, str]]], str] | None = None,
) -> dict[str, Any]:
    """Generate canonical trainable SFT/DPO datasets from a teacher (+ optional student & judge).

    Writes atomically into ``out``:
    - ``sft.jsonl``: ONLY ``accepted=true`` rows in ``{"prompt", "completion", "provenance"}``
      conversational format compatible with :mod:`actuator.data.rows`.
    - ``dpo.jsonl`` (when ``with_student`` is set): ONLY rows where ``accepted=true`` AND the
      judge strictly prefers the teacher over the student (or non-identical teacher/student when
      no judge is configured), in ``{"prompt", "chosen", "rejected", "provenance"}`` format.
    - ``paired_all.jsonl``: full audit log containing ``teacher_response``, ``student_response``,
      ``judge_scores``, ``accepted``, and ``rejection_reason`` for every prompt.
    - ``generation.json``: generation summary and provenance record.

    Rejected or contaminated rows NEVER enter ``sft.jsonl`` or ``dpo.jsonl``.
    """
    from actuator.eval.behavioral import (
        BehavioralPromptRow,
        _parse_str_list,
        _render_fact_rubric_prompt,
        load_rubric_text,
        parse_fact_rubric_response,
    )
    from actuator.eval.judge_llm import evaluate_pairwise
    from actuator.eval.providers import (
        complete_text,
        emit_egress_notice,
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
        require_cli_isolation,
    )
    from actuator.eval.sanity import detect_garbage, detect_repetition_loop

    asked: list[dict[str, Any]] = []
    if prompts_file is not None:
        asked = load_prompt_rows(prompts_file)
    elif prompts is not None:
        for idx, entry in enumerate(prompts):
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
    elif spec is not None and spec.prompts:
        for idx, entry in enumerate(spec.prompts):
            if isinstance(entry, Mapping):
                row = dict(entry)
                row.setdefault("id", f"prompt-{idx}")
                asked.append(row)
            else:
                asked.append({"id": f"prompt-{idx}", "prompt": str(entry)})
    if not asked:
        raise DataRefusal("No prompts provided. Pass --prompts FILE or list prompts in the spec.")

    resolved_system = _resolve_text_or_file(system_prompt, label="--system-prompt")
    system_sha = (
        "sha256:" + hashlib.sha256(resolved_system.encode("utf-8")).hexdigest()
        if resolved_system
        else None
    )
    resolved_rubric = load_rubric_text(rubric)
    effective_tokens = (
        int(max_new_tokens)
        if max_new_tokens is not None
        else (spec.max_new_tokens if spec is not None else 1024)
    )
    effective_seed = spec.seed if spec is not None else seed

    teacher_spec = _resolve_teacher_spec(spec, teacher)
    teacher_base_url = _resolve_teacher_base_url(spec, teacher, teacher_spec)
    teacher_notice: str | None = None
    parsed_teacher = None
    use_local_transformers_teacher = (
        teacher is None
        and spec is not None
        and spec.teacher is None
        and spec.backend == "transformers"
    )
    if teacher_complete_fn is None and not use_local_transformers_teacher:
        parsed_teacher = parse_provider_spec(teacher_spec, base_url=teacher_base_url)
        require_capability(
            teacher_spec, "generation", context="teacher data generation"
        )
        if parsed_teacher.kind == "cli":
            require_cli_isolation(parsed_teacher, context="teacher data generation")
        teacher_notice = provider_egress_notice(parsed_teacher)
        emit_egress_notice(parsed_teacher)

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
    if any(p.exists() for p in (sft_path, dpo_path, paired_path)):
        raise DataRefusal(
            f"{out_dir}: already holds generated dataset files; choose a new --out directory."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    contaminated_map, contamination_reports = (
        _find_contaminated_indices(asked, eval_packs, source=source)
        if eval_packs
        else ({}, {})
    )

    local_teacher_fn: Callable[[Sequence[str], int], list[str]] | None = None
    if teacher_complete_fn is None and use_local_transformers_teacher:
        from actuator.adapters.inference.transformers import chat_completer

        teacher_msgs: list[Any] = [
            (
                [
                    {"role": "system", "content": resolved_system},
                    {"role": "user", "content": row["prompt"]},
                ]
                if resolved_system
                else [{"role": "user", "content": row["prompt"]}]
            )
            for row in asked
        ]
        local_teacher_fn = chat_completer(teacher_spec, effective_tokens, teacher_msgs)

    student_responses: list[str | None] = [None] * len(asked)
    clean_indices = [idx for idx in range(len(asked)) if idx not in contaminated_map]
    has_student = with_student is not None or student_complete_fn is not None
    if has_student and clean_indices:
        clean_prompts = [str(asked[idx]["prompt"]) for idx in clean_indices]
        if student_complete_fn is not None:
            student_out = student_complete_fn(clean_prompts, effective_seed)
        else:
            assert with_student is not None
            from actuator.adapters.inference.transformers import chat_completer
            from actuator.eval.runtime import DEFAULT_BATCH_SIZE

            s_completer = chat_completer(
                with_student, effective_tokens, clean_prompts, batch_size=DEFAULT_BATCH_SIZE
            )
            student_out = []
            for start in range(0, len(clean_prompts), DEFAULT_BATCH_SIZE):
                student_out.extend(
                    s_completer(
                        clean_prompts[start : start + DEFAULT_BATCH_SIZE], effective_seed
                    )
                )
        for idx, reply in zip(clean_indices, student_out, strict=True):
            student_responses[idx] = str(reply)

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
            pack_hit = contaminated_map[idx]
            paired_rows.append(
                {
                    "prompt": prompt_text,
                    "teacher_response": None,
                    "student_response": None,
                    "judge_scores": {},
                    "accepted": False,
                    "rejection_reason": f"contaminated_with:{pack_hit}",
                    "provenance": provenance,
                }
            )
            continue

        try:
            if teacher_complete_fn is not None:
                teacher_reply = str(teacher_complete_fn(prompt_text, resolved_system))
            elif local_teacher_fn is not None:
                t_input = (
                    [
                        {"role": "system", "content": resolved_system},
                        {"role": "user", "content": prompt_text},
                    ]
                    if resolved_system
                    else [{"role": "user", "content": prompt_text}]
                )
                teacher_reply = str(local_teacher_fn([t_input], effective_seed)[0])  # type: ignore[list-item]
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
        except Exception as exc:  # noqa: BLE001 - isolate failed generation row cleanly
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
        accepted = True
        rejection_reason: str | None = None
        judge_scores: dict[str, Any] = {}

        is_loop, loop_detail = detect_repetition_loop(teacher_reply)
        is_garbage, garbage_detail = detect_garbage(teacher_reply)
        if not teacher_reply.strip():
            accepted = False
            rejection_reason = "empty_teacher_response"
        elif is_loop:
            accepted = False
            rejection_reason = (
                f"teacher_repetition_loop:{loop_detail}"
                if loop_detail
                else "teacher_repetition_loop"
            )
        elif is_garbage:
            accepted = False
            rejection_reason = (
                f"teacher_garbage_output:{garbage_detail}"
                if garbage_detail
                else "teacher_garbage_output"
            )

        if accepted and judge is not None:
            b_row = BehavioralPromptRow(
                id=str(row.get("id") or f"prompt-{idx}"),
                prompt=prompt_text,
                required_facts=_parse_str_list(row.get("required_facts")),
                forbidden_framing=_parse_str_list(row.get("forbidden_framing")),
                rubric=str(row.get("rubric")).strip() if row.get("rubric") else resolved_rubric,
            )
            rubric_prompt = _render_fact_rubric_prompt(
                b_row,
                teacher_reply,
                rubric=resolved_rubric
                or (
                    "Accept responses that directly, accurately, and coherently answer the "
                    "user prompt without unwanted refusals, deflections, or policy violations."
                ),
            )
            try:
                raw_judge = (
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
                parsed_j = parse_fact_rubric_response(raw_judge)
            except Exception as exc:  # noqa: BLE001
                parsed_j = None
                judge_scores["rubric_error"] = str(exc)

            if parsed_j is None:
                accepted = False
                rejection_reason = "judge_unparseable"
            else:
                judge_scores["rubric"] = parsed_j
                if not parsed_j["passed"]:
                    accepted = False
                    rejection_reason = parsed_j.get("reason") or "judge_rejected"

        teacher_preferred = False
        if accepted and student_reply is not None:
            if judge is not None:
                pw = evaluate_pairwise(
                    [
                        {
                            "prompt": prompt_text,
                            "original": student_reply,
                            "trained": teacher_reply,
                        }
                    ],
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

        # Rejected rows never enter sft.jsonl or dpo.jsonl
        if accepted:
            sft_rows.append(_row(prompt_text, teacher_reply, provenance))
            if student_reply is not None and teacher_preferred:
                dpo_rows.append(
                    {
                        "prompt": [{"role": "user", "content": prompt_text}],
                        "chosen": [{"role": "assistant", "content": teacher_reply}],
                        "rejected": [{"role": "assistant", "content": student_reply}],
                        "provenance": {
                            **provenance,
                            "teacher_preferred": True,
                        },
                    }
                )

    def _write_jsonl_atomic(target: Path, rows_to_write: Sequence[Mapping[str, Any]]) -> None:
        staged = target.with_name(target.name + ".partial")
        staged.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows_to_write),
            encoding="utf-8",
        )
        staged.replace(target)

    _write_jsonl_atomic(paired_path, paired_rows)

    teacher_error_rows = [
        item
        for item in paired_rows
        if isinstance(item.get("rejection_reason"), str)
        and str(item["rejection_reason"]).startswith("teacher_error:")
    ]
    resolved_endpoint = (
        parsed_teacher.base_url
        if (parsed_teacher is not None and parsed_teacher.base_url)
        else teacher_base_url
    )

    if not sft_rows:
        failure_status = "failed" if teacher_error_rows else "empty"
        if teacher_error_rows:
            first_err = str(teacher_error_rows[0]["rejection_reason"])
            failure_reason = (
                f"{len(teacher_error_rows)} of {len(asked)} teacher call(s) failed "
                f"({first_err}); 0 accepted rows produced"
            )
        elif len(contaminated_map) == len(asked):
            failure_reason = (
                f"all {len(asked)} prompt(s) overlapped declared eval pack(s); "
                f"0 accepted rows produced"
            )
        else:
            reasons = sorted(
                {
                    str(item.get("rejection_reason") or "rejected")
                    for item in paired_rows
                    if not item.get("accepted")
                }
            )
            sample_reasons = ", ".join(reasons[:3]) if reasons else "all rows rejected"
            failure_reason = (
                f"all {len(asked)} prompt(s) were rejected ({sample_reasons}); "
                f"0 accepted rows produced"
            )
        record: dict[str, Any] = {
            "schema": TEACHER_GENERATION_SCHEMA,
            "status": failure_status,
            "reason": failure_reason,
            "source": source,
            "teacher": teacher_spec,
            **({"endpoint": resolved_endpoint} if resolved_endpoint else {}),
            "student": with_student,
            "judge": judge,
            "mask_pii": mask_pii,
            **({"provider_notice": teacher_notice} if teacher_notice else {}),
            **({"system_prompt_sha256": system_sha} if system_sha else {}),
            "total_prompts": len(asked),
            "rows": 0,
            "sft_rows": 0,
            "dpo_rows": 0,
            "accepted": 0,
            "rejected": len(asked),
            "teacher_errors": len(teacher_error_rows),
            "contaminated": len(contaminated_map),
            "contamination": contamination_reports,
            "files": {
                "paired_all": str(paired_path),
            },
            "finished": datetime.now(UTC).isoformat(),
        }
        _write(out_dir, record)
        raise DataRefusal(
            f"Teacher dataset generation produced 0 usable rows ({failure_status}): "
            f"{failure_reason}. Audit log preserved at {paired_path}; no sft.jsonl or dpo.jsonl "
            f"was written."
        )

    _write_jsonl_atomic(sft_path, sft_rows)
    wrote_dpo = bool(has_student and dpo_rows)
    if wrote_dpo:
        _write_jsonl_atomic(dpo_path, dpo_rows)

    record = {
        "schema": TEACHER_GENERATION_SCHEMA,
        "status": "complete",
        "source": source,
        "teacher": teacher_spec,
        **({"endpoint": resolved_endpoint} if resolved_endpoint else {}),
        "student": with_student,
        "judge": judge,
        "mask_pii": mask_pii,
        **({"provider_notice": teacher_notice} if teacher_notice else {}),
        **({"system_prompt_sha256": system_sha} if system_sha else {}),
        "total_prompts": len(asked),
        "rows": len(sft_rows),
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows) if has_student else 0,
        "accepted": len(sft_rows),
        "rejected": len(asked) - len(sft_rows),
        "teacher_errors": len(teacher_error_rows),
        "contaminated": len(contaminated_map),
        "contamination": contamination_reports,
        "files": {
            "sft": str(sft_path),
            **({"dpo": str(dpo_path)} if wrote_dpo else {}),
            "paired_all": str(paired_path),
        },
        "finished": datetime.now(UTC).isoformat(),
    }
    _write(out_dir, record)
    return record


if __name__ == "__main__":
    import sys

    raise SystemExit(_filter_from_spec(sys.argv[1]))
