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

:func:`filter_prompts` keeps the prompts GRPO can learn from: those whose sampled answers, with
GRPO's own sampling, do not all earn the same reward (a group of equal rewards has no advantage
and no gradient, which TRL logs as ``frac_reward_zero_std``; DAPO's dynamic sampling drops such
groups).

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

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal
from actuator.recipes.data import GenerateSpec

__all__ = ["FILTER_SCHEMA", "GENERATION_SCHEMA", "filter_prompts", "filter_record", "generate"]

GENERATION_SCHEMA = "actuator.data-generation/v1"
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

FILTER_TOKENS = 512
"""``data filter``'s answer bound: TRL 1.14.2's ``GRPOConfig.max_completion_length`` default."""


def generate(
    spec: GenerateSpec,
    out: str | Path,
    *,
    source: str,
    documents: str | Path | None = None,
    best_of: int = 1,
    reward: str | None = None,
    pairs: bool = False,
    count: int | None = None,
) -> dict[str, Any]:
    """Write ``<out>/generated.jsonl`` and ``<out>/generation.json``; return the record.

    ``documents``: a document, or a folder of them, read by ``data.documents.texts``, whose
    question-and-answer rows the model writes, in place of ``spec.prompts``; ``count``, the
    questions asked of each document (:data:`PAIRS_PER_DOCUMENT` when ``None``). ``best_of`` (2 or
    more) with ``reward`` (the reward grammar, ``transform.reward``'s): the best of that many
    answers a prompt; ``pairs``, the best and the worst as a preference pair."""
    if documents is not None and spec.prompts:
        raise DataRefusal(
            "the spec names prompts and --documents names documents; ask one or the other"
        )
    if documents is None and not spec.prompts:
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
    if best_of > 1 and (spec.samples > 1 or documents is not None):
        raise DataRefusal(
            "--best-of asks each prompt N times and keeps one answer; it takes the spec's "
            "prompts with samples: 1"
        )
    asked, origins = _asks(spec, documents, PAIRS_PER_DOCUMENT if count is None else count)
    if reward is not None:  # refused before any model is loaded, as `train` refuses it
        from actuator.probes.reward import reward_problem, spec_problem

        problem = spec_problem(reward) or reward_problem(reward, asked)
        if problem is not None:
            raise DataRefusal(problem)
    answers = best_of if best_of > 1 else spec.samples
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
        "spec": spec.model_dump(mode="json"),
        **({"documents": str(documents)} if documents is not None else {}),
        **({"count": count} if count is not None else {}),
        **({"best_of": best_of, "reward": reward, "pairs": pairs} if best_of > 1 else {}),
        "rows": 0,
        "asked": 0,
        "of": total,
        "started": datetime.now(timezone.utc).isoformat(),
    }
    _write(out, record)
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    batch = 1 if spec.backend == "ollama" else DEFAULT_BATCH_SIZE
    kept: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in asked]
    try:
        complete = (
            _ollama(spec, disable_thinking=(documents is not None))
            if spec.backend == "ollama"
            else _transformers(
                spec,
                batch,
                asked,
                enable_thinking=(False if documents is not None else None),
            )
        )
        with partial.open("w", encoding="utf-8") as stream:
            for sample in range(answers):
                seed = spec.seed + sample
                for start in range(0, len(asked), DEFAULT_BATCH_SIZE):
                    prompts = [row["prompt"] for row in asked[start : start + DEFAULT_BATCH_SIZE]]
                    for offset, text in enumerate(complete(prompts, seed)):
                        index = start + offset
                        provenance = {
                            "backend": spec.backend,
                            "model": spec.model,
                            "prompt_index": index,
                            "sample": sample,
                            "seed": seed,
                            "batch_size": batch,
                            **origins[index],
                        }
                        if best_of > 1:  # graded once every answer is in
                            kept[index].append((text, provenance))
                            continue
                        rows = (
                            _questions(text)
                            if documents is not None
                            else [(asked[index]["prompt"], text)]
                        )
                        for question, answer in rows:
                            stream.write(json.dumps(_row(question, answer, provenance)) + "\n")
                        record["rows"] += len(rows)
                        if documents is not None and not rows:
                            record["unread"] = record.get("unread", 0) + 1
                    stream.flush()
                    record["asked"] += len(prompts)
                    _write(out, record)
                    print(f"asked {record['asked']} of {total}", flush=True)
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
            why = (
                f"{record['unread']} of {total} answers could not be read as the JSON list of "
                f"questions and answers the prompt asks for"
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
            finished=datetime.now(timezone.utc).isoformat(),
        )
        _write(out, record)
        raise DataRefusal(f"{record['reason']}: {advice}")
    partial.replace(final)
    record.update(status="complete", finished=datetime.now(timezone.utc).isoformat())
    _write(out, record)
    return record


def filter_prompts(
    data: str | Path,
    *,
    model: str,
    reward: str,
    samples: int,
    out: str | Path,
    max_new_tokens: int = FILTER_TOKENS,
    seed: int = 0,
) -> dict[str, Any]:
    """Keep the rows of ``data`` whose prompts ``model`` solves sometimes but not always: each
    prompt answered ``samples`` times with GRPO's own sampling (TRL 1.14.2's defaults,
    ``inference.transformers.GRPO_SAMPLING``; the answers bounded by ``max_new_tokens``, GRPO's
    default completion length), graded by ``reward`` as GRPO grades them, and the row kept when
    the rewards are not all equal. The kept rows are written to ``out`` unchanged (staged as
    ``<out>.partial`` and renamed when complete), and the record beside them
    (:func:`filter_record`), which is returned: ``kept`` of ``of``; ``all_alike``, the rows left
    out, of them ``always_solved`` (every reward 1) and ``never_solved`` (every reward 0), the
    rest alike at another reward; and the settings."""
    from actuator.adapters.inference.transformers import GRPO_SAMPLING, chat_completer
    from actuator.data.rows import validate
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE
    from actuator.probes.reward import reward_problem, spec_problem

    if samples < 2:
        raise DataRefusal(
            f"--samples {samples}: it takes at least 2 answers a prompt to see whether they differ"
        )
    rows = validate(data)
    if any(not isinstance(row.get("prompt"), str | list) for row in rows.rows):
        raise DataRefusal(f"{data}: every row needs a prompt for the model to answer")
    problem = spec_problem(reward) or reward_problem(reward, rows.rows)
    if problem is not None:
        raise DataRefusal(problem)
    target = Path(out)
    staged = target.with_name(target.name + ".partial")
    if target.exists() or staged.exists():
        raise DataRefusal(f"{target} already exists; write the kept rows to a new file")
    prompts = [row["prompt"] for row in rows.rows]
    complete = chat_completer(model, max_new_tokens, prompts, sampling=GRPO_SAMPLING)
    answers: list[list[str]] = [[] for _ in prompts]
    for sample in range(samples):
        for start in range(0, len(prompts), DEFAULT_BATCH_SIZE):
            for offset, text in enumerate(
                complete(prompts[start : start + DEFAULT_BATCH_SIZE], seed + sample)
            ):
                answers[start + offset].append(text)
        print(f"answered every prompt {sample + 1} of {samples} times", flush=True)
    rewards = _grade(reward, rows.rows, answers, chat=True)
    kept = [row for row, scores in zip(rows.rows, rewards, strict=True) if len(set(scores)) > 1]
    alike = [scores[0] for scores in rewards if len(set(scores)) == 1]
    target.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text("".join(json.dumps(row) + "\n" for row in kept), encoding="utf-8")
    staged.replace(target)
    record = {
        "schema": FILTER_SCHEMA,
        "source": str(data),
        "kept": len(kept),
        "of": len(rows.rows),
        "all_alike": len(alike),
        "always_solved": sum(score == 1 for score in alike),
        "never_solved": sum(score == 0 for score in alike),
        "model": model,
        "reward": reward,
        "samples": samples,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
    }
    filter_record(target).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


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
    if documents is None:
        asked = [
            dict(entry) if isinstance(entry, dict) else {"prompt": entry} for entry in spec.prompts
        ]
        return asked, [{} for _ in asked]
    from actuator.data.documents import texts

    asked, origins = [], []
    for number, text in enumerate(texts(documents)):
        pieces = _pieces(text)
        for piece_number, piece in enumerate(pieces):
            share = max(1, count // len(pieces))
            asked.append({"prompt": QUESTIONS.format(pairs=share, text=piece)})
            origins.append({"document": number, "piece": piece_number})
    if not asked:
        raise DataRefusal(f"{documents}: no text was found to write questions from")
    return asked, origins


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


def _grade(
    reward: str, rows: Sequence[Mapping[str, Any]], answers: Sequence[Sequence[str]], *, chat: bool
) -> list[list[float]]:
    """Each row's answers graded by ``reward`` as GRPO grades a group (``measure.grade``):
    every answer beside its row's columns, the prompt in TRL's conversational form."""
    from actuator.adapters.trl.measure import grade

    flat = [(dict(row), text) for row, group in zip(rows, answers, strict=True) for text in group]
    plan = {"rows": [row for row, _ in flat], "shape": "prompt-only"}
    measured = {
        "completions": [text for _, text in flat],
        "completion_ids": [[] for _ in flat],
        "chat": chat,
    }
    scores = grade(reward, plan, measured)
    out, start = [], 0
    for group in answers:
        out.append(scores[start : start + len(group)])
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
        best = max(range(len(group)), key=lambda i: (scores[i], -i))
        provenance = {**group[best][1], "reward": scores[best], "best_of": len(group)}
        if not pairs:
            rows.append(_row(row["prompt"], group[best][0], provenance))
            continue
        worst = min(range(len(group)), key=lambda i: (scores[i], i))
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
