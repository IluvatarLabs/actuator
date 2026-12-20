"""Read a user's rows, map them to TRL's dataset formats, split them, check them.

Inputs: ``.jsonl``, ``.json`` (a JSON array of records, or JSON Lines, as the ``datasets``
library's ``json`` loader reads either), ``.csv``, ``.parquet`` (``pyarrow``, installed with
``[trl]``), or ``.txt`` with one example per line (a pasted list; each line becomes a ``text``
row, the mapping of the ``datasets`` library's ``text`` loader). Every row is mapped to one
of TRL's own formats, which the trainers read as they are:

====================  =========================================  ==========================
shape                 fields                                     methods
====================  =========================================  ==========================
text                  ``text``                                   sft, distill
messages              ``messages`` (role/content turns)          sft, distill
prompt-completion     ``prompt``, ``completion``                 sft, distill
preference            ``prompt``, ``chosen``, ``rejected``       dpo, orpo, kto, reward
unpaired-preference   ``prompt``, ``completion``, ``label``      kto
prompt-only           ``prompt`` (and the reward's column)       grpo
tasks                 ``task_index``, ``task``                   grpo
====================  =========================================  ==========================

A row's format is told by its own defining fields, one precedence for every file
(:data:`_FORMATS`), method-aware as TRL's trainers are (each reads its own
fields): when the method is known (``train --goal``, ``actuator data split --method``) the first
format that method trains wins; otherwise the first in this order:

1. preference: ``chosen`` and ``rejected``, with ``prompt`` (and ``input``) when present; a
   prompt of another form than the answers (a text prompt beside conversations) is not read, and
   the prompt is the turns both answers share, TRL's own rule for an implicit prompt
   (``trl.data_utils.extract_prompt`` and ``maybe_extract_prompt``, ``data_utils.py:657-694`` at
   1.14.2);
2. unpaired preference: ``prompt``, ``completion`` and ``label`` (true or false);
3. conversational: OpenAI-style ``messages`` (TRL's own shape, with its ``tools``), each turn a
   ``role`` and its content, as TRL's ``is_conversational`` reads it (``data_utils.py:184-198``); a
   turn with no role is refused (``from``/``value`` turns are ShareGPT's: map that column to
   ``conversations``); then ShareGPT ``conversations`` of ``from``/``value``, with ``system`` and
   ``tools`` when present: TRL's own key rename (``maybe_convert_to_chatml``) plus the role values
   a chat template does not know (ShareGPT / ChatML role normalization):
   ``human`` → ``user``, ``gpt`` → ``assistant``, ``observation`` → ``tool``, a ``function_call``
   turn (``{"name", "arguments"}`` as JSON) → an assistant turn's ``tool_calls``; a leading
   ``system`` turn, else the ``system`` column, is the system turn; ``tools`` becomes TRL's
   ``tools`` column of JSON schemas;
4. Dolly: ``instruction``, ``context``, ``response``: the instruction, then its passage after a
   blank line, and the response;
5. Alpaca: ``instruction`` and ``output``, with ``input``, ``system`` and ``history`` when present:
   one user turn, the instruction then the input after a blank line (the Alpaca template's order),
   and one assistant turn, after its ``system`` turn and the earlier turns its ``history`` holds as
   ``[question, answer]`` pairs;
6. prompt-completion: ``prompt`` and ``completion``;
7. prompt-only: ``prompt``;
8. text: ``text``, last, as TRL reads it.

``input`` beside a text ``prompt`` is joined after it, as the alpaca rule joins it. A column that
is not part of the form the trainer trains on is named (:attr:`Validated.unused_columns`, the
preview, ``split.json``, ``train``'s summary), so nothing is dropped silently. Each row has one
form. What it keeps is decided by the keys the trainers read as fields (:data:`_TRL_KEYS`): its
form's own, and every column outside that set, which rides along as TRL's convention has it (to a
reward, which receives every other column, and to the scorer: GRPO's ``answer`` or ``check``,
``tools``, a generated row's ``provenance``); a key of that set that is not its form's (another
form's field, a tokenised column) is left out, because a trainer would read it as its field;
the image columns are read as the row's images (below). An empty ``tools`` (an empty CSV cell) is
no tools. A split the data step wrote is read
again by the shape its ``split.json`` records, never told again. A value JSON cannot hold (a date,
bytes) is written as its text, never a reason to refuse.

A mapping, ``columns``, reads exactly the columns it names, LLaMA-Factory's ``dataset_info`` rule
(``converter.py:410,423``): ``{"question": "prompt", "answer": "completion"}`` (``--columns
question=prompt,answer=completion``) renames each named column to one of :data:`TARGETS` (TRL's
names and the formats' own) or keeps it under its own name (``messages=messages``); every column it
does not name is not read; the format is then told from the mapped columns by the same order, and
the row has that one form under a mapping too: another form's field is left out even when the
mapping names it as itself. A named column a row lacks is absent from that row, as in the
whole-file reading (``datasets``' JSON loader reads it as null); one no row has is refused, a
misspelt name. :func:`preview` reports which column was
read as each field (``read``). Several columns joined by ``+`` (``question+context=prompt``) are
read as one text field, joined by a blank line in the order named, as the alpaca rule joins an
input after its instruction.
A Hub dataset is read with ``datasets.load_dataset`` at its pinned revision, its
configuration and split named in the one string ``owner/name[/config[/split]][@revision]`` (the
Hub's own viewer path, ``huggingface.co/datasets/owner/name/viewer/config/split``; :func:`hub_rows`)
and then validated like a file. A Hub dataset's and a Parquet file's rows lose the nulls Arrow
fills in for a nested key a record lacks, TRL's documented remedy (:func:`_unfilled`).

A row may carry images, in TRL's own columns: ``images``, a list, or ``image``, one (a column of
another name is read as one of them by a mapping, ``--columns photo=image``). Each entry
is an image file's path, absolute or relative to the data file's folder, or an image as the
``datasets`` library holds an image column and writes it to Parquet, ``{"bytes", "path"}``
(``datasets.Image``'s storage, 4.8.5 ``features/image.py:92``): its bytes where it holds them,
else its file, the order ``datasets`` decodes one in (``:169-192``). An image held as bytes (a
Parquet file's, a Hub dataset's) stays in its table: as its rows are read, a few at a time, it is
checked and named by its SHA-256 (:func:`_in_table`), and its bytes are read from the table
again only when the split is written, straight into the split (:func:`_from_tables`), so a set's
images are never all in memory, none is decoded, Actuator writes each once, and a preview writes
nothing. The split holds every image's bytes: :func:`write_split` writes each into the
split's own ``images`` folder, once, named by its SHA-256, and the rows it writes name those
files, as absolute paths, in ``images`` alone (a single ``image`` becomes a list of one, which is
what TRL's vision collator makes of it, ``sft_trainer.py:656-659`` at 1.14.2); in a set where any
row carries images, a row without one holds ``images: []``, the value that collator reads as none
(``:659-662``). A set with no images is read and written with its image columns left out.
Every image must open in Pillow, as the ``datasets`` image feature opens one
(:func:`_image`); opening reads its header, and nothing is decoded. Where a row's images go is
TRL's rule (``trl.data_utils.prepare_multimodal_messages``, ``data_utils.py:75-107``), which
:func:`_placed` applies before anything is spent; such a set is written in turns, a text prompt
as one user turn and each text answer as one assistant turn (:func:`conversational`), since TRL
places images in turns only. Rows read as ``text`` that carry images, where
no text marks an image's place with a placeholder (:data:`_IMAGE_TOKEN`), are image -> text
pairs (an image dataset of images and their captions or transcriptions): each becomes a prompt
and its completion in turns, a user turn holding its images and the text as the assistant's
answer (:func:`_paired`); an instruction for every row is the system prompt
(:func:`with_system_prompt`). Rows whose texts all mark their images keep them as the model's own
image tokens, as TRL reads such text; a file where some do and some do not is refused
(:func:`_marked`). A row's images are part of it by their bytes:
two rows with the same text and other images are two rows, and one image under two names is one
(:func:`_content`, :func:`near_duplicates`). :attr:`Validated.images` counts the rows that carry
images and :attr:`Validated.content` is the digest of their bytes.

A container task set, ``harbor:<task set>`` (:func:`hub_validated`), is a Hub dataset id,
optionally ``@<revision>``, or a folder on this computer, of tasks: each a folder with an
instruction, a container and tests (:class:`~actuator.adapters.trl.harbor_native.HarborSpec`).
Its tasks are its rows, ``{"task_index", "task"}``, listed by ``HarborSpec`` itself
(:func:`_task_set`), the shape ``tasks``, which GRPO trains.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal, install_command, plain_error, refusal_record

if TYPE_CHECKING:
    import datasets

__all__ = [
    "CONTAMINATION_NGRAM",
    "CONTAMINATION_THRESHOLD",
    "GOAL_KINDS",
    "PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS",
    "RESERVED_CHAT_TEMPLATE_KWARGS",
    "SHAPES",
    "SPLIT_SCHEMA",
    "SUFFIXES",
    "TARGETS",
    "DataRefusal",
    "Validated",
    "auto_map_columns",
    "clean_chat_template_kwargs",
    "contamination",
    "conversational",
    "dataset_parts",
    "decontaminate",
    "distinct_examples",
    "hub_parts",
    "hub_rows",
    "hub_validated",
    "images_digest",
    "iter_rows_as_trained",
    "load_hub",
    "mix",
    "near_duplicates",
    "parse_columns",
    "parse_qa_text",
    "pretokenize_text_dataset_fast",
    "preview",
    "prompted",
    "rows_as_trained",
    "split",
    "split_parts",
    "supports_per_row_chat_template_kwargs",
    "validate",
    "validate_chat_template_kwargs_rows",
    "with_system_prompt",
    "write_split",
]

_SFT = ("sft", "distill")
SHAPES: dict[str, tuple[str, ...]] = {
    "text": _SFT,
    "messages": (*_SFT, "self_distill", "sdpo", "mopd"),
    "prompt-completion": (*_SFT, "es", "self_distill", "sdpo", "mopd"),
    "preference": ("dpo", "orpo", "simpo", "kto", "reward"),
    "unpaired-preference": ("kto",),
    "prompt-only": ("grpo", "es", "self_distill", "sdpo", "mopd"),
    "tasks": ("grpo", "es", "sdpo"),
    "retrieval-pairs": ("embed", "rerank"),
    "scored-pairs": ("embed", "rerank"),
    "decision": ("decision",),
    "router-traces": ("router",),
}
"""Shape -> the ``transform.kind`` values that train on it."""

GOAL_KINDS = {
    "sft": "sft",
    "preference": "dpo",
    "distill": "distill",
    "reward": "reward",
    "es": "es",
    "embed": "embed",
    "rerank": "rerank",
    "decision": "decision",
    "classifier": "decision",
    "router": "router",
    "self-distill": "self_distill",
    "sdft": "self_distill",
    "opsd": "self_distill",
}
"""A goal (``actuator train --goal``, a train job's ``goal``) -> the method it trains; ``auto``,
absent here, leaves the method to the data. The one table ``train`` and :func:`preview` read."""

_FORMATS: tuple[tuple[str, str, frozenset[str], frozenset[str]], ...] = (
    # (format, the shape it becomes, the fields that identify it, the fields it also reads when
    # present), in the one precedence order (the module docstring).
    # `tools` is read wherever TRL 1.14.2's trainer renders it: SFT (sft_trainer.py:1545), DPO
    # (dpo_trainer.py:1062) and KTO (kto_trainer.py:1073), not GRPO's dataset rows.
    (
        "preference",
        "preference",
        frozenset({"chosen", "rejected"}),
        frozenset({"prompt", "input", "tools"}),
    ),
    (
        "unpaired preference",
        "unpaired-preference",
        frozenset({"prompt", "completion", "label"}),
        frozenset({"input", "tools"}),
    ),
    (
        "decision",
        "decision",
        frozenset({"state", "expected_output"}),
        frozenset({"questions", "session_id", "metadata"}),
    ),
    (
        "router-traces",
        "router-traces",
        frozenset({"messages", "scores"}),
        frozenset({"metadata", "metrics", "costs", "group_id", "session_id", "routing"}),
    ),
    (
        "router-traces-prompt",
        "router-traces",
        frozenset({"prompt", "scores"}),
        frozenset({"metadata", "metrics", "costs", "group_id", "session_id", "routing"}),
    ),
    ("chat messages", "messages", frozenset({"messages"}), frozenset({"tools"})),
    ("sharegpt", "messages", frozenset({"conversations"}), frozenset({"system", "tools"})),
    ("dolly", "messages", frozenset({"instruction", "context", "response"}), frozenset()),
    (
        "alpaca",
        "messages",
        frozenset({"instruction", "output"}),
        frozenset({"input", "system", "history"}),
    ),
    (
        "prompt-completion",
        "prompt-completion",
        frozenset({"prompt", "completion"}),
        frozenset({"input", "tools"}),
    ),
    ("prompt-only", "prompt-only", frozenset({"prompt"}), frozenset({"input"})),
    (
        "retrieval-pairs",
        "retrieval-pairs",
        frozenset({"query", "positive"}),
        frozenset({"negative", "negatives"}),
    ),
    (
        "anchor-positive",
        "retrieval-pairs",
        frozenset({"anchor", "positive"}),
        frozenset({"negative", "negatives"}),
    ),
    (
        "scored-query-doc",
        "scored-pairs",
        frozenset({"query", "document", "label"}),
        frozenset({"score"}),
    ),
    (
        "scored-query-doc-score",
        "scored-pairs",
        frozenset({"query", "document", "score"}),
        frozenset({"label"}),
    ),
    (
        "scored-sentences",
        "scored-pairs",
        frozenset({"sentence1", "sentence2", "score"}),
        frozenset({"label"}),
    ),
    (
        "scored-sentences-label",
        "scored-pairs",
        frozenset({"sentence1", "sentence2", "label"}),
        frozenset({"score"}),
    ),
    ("text", "text", frozenset({"text"}), frozenset()),
)
"""The formats a row is read as, in precedence order."""

_TRL_KEYS = frozenset(
    {"prompt", "completion", "chosen", "rejected", "label", "messages", "text", "conversations"}
    | {"input_ids", "attention_mask", "labels", "completion_mask", "assistant_masks"}
    | {"seq_lengths", "image", "images", "chat_template_kwargs"}
    | {"ref_chosen_logps", "ref_rejected_logps", "ref_logps", "ref_KL_logps"}
)
"""The row keys the trainers read as fields: a row keeps those of its own form and leaves out the
others, under a mapping too. First TRL 1.14.2's dataset keys (``data_utils.py:184,214-223``;
``conversations``, which its SFT converts, ``sft_trainer.py:1510-1518``), where a trainer reads
another form's as its field (TRL's SFT takes any row with ``prompt`` as prompt-completion,
``sft_trainer.py:1552``; ``apply_chat_template`` refuses a key set no form has,
``data_utils.py:214-224``). Then the keys of a prepared row, which change what is trained:
``input_ids`` marks the set tokenised and skips tokenising (``sft_trainer.py:1482``), ``labels``
is kept as the loss's labels (``:1642``; collator ``:480``), ``completion_mask`` and
``assistant_masks`` mask them (``:1644-1646``), ``seq_lengths`` sets the collator's positions
(``:479``); ``attention_mask`` is kept by pre-tokenized dataset preparation alongside
``labels`` and ``input_ids``; ``image`` and
``images`` choose the vision path (``sft_trainer.py:1054``,
``dpo_trainer.py:727``, ``kto_trainer.py:770``, ``grpo_trainer.py:2462-2465``);
``chat_template_kwargs`` goes into every chat-template call (``sft_trainer.py:1550``,
``dpo_trainer.py:1064``, ``kto_trainer.py:1075``) and is validated and preserved per row
(:func:`_parse_chat_template_kwargs`, :func:`clean_chat_template_kwargs`); ``ref_chosen_logps``,
``ref_rejected_logps`` (``dpo_trainer.py:183-186``), ``ref_logps`` and ``ref_KL_logps``
(``kto_trainer.py:206-209``) replace the reference model's log-probabilities. None of the other
prepared-row keys is ever kept; ``image`` and ``images`` are read apart, as the row's images
(:func:`_image_entries`). Every other column rides along."""

_TRAINED = {
    "text": frozenset({"text"}),
    "messages": frozenset({"messages", "tools"}),
    "prompt-completion": frozenset({"prompt", "completion", "tools"}),
    "preference": frozenset({"prompt", "chosen", "rejected", "tools"}),
    "unpaired-preference": frozenset({"prompt", "completion", "label", "tools"}),
    "prompt-only": frozenset({"prompt"}),
    "tasks": frozenset({"task_index"}),
    "retrieval-pairs": frozenset({"query", "positive", "negative", "negatives"}),
    "scored-pairs": frozenset({"query", "document", "label"}),
    "decision": frozenset({"state", "expected_output", "questions"}),
    "router-traces": frozenset({"messages", "prompt", "scores", "metadata"}),
}
"""The fields each shape trains and is judged on: its own TRL keys, and ``tools`` where its
trainer renders them (:data:`_FORMATS`); a task by its place in the task set. :func:`split`
tells copies apart by these and a row's images' bytes (:func:`_content`)."""

_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant", "system": "system", "observation": "tool"}
_SHAREGPT_ROLES |= {role: role for role in ("user", "assistant", "tool")}
_TOOL_CALL = "function_call"
"""LLaMA-Factory's ShareGPT tag for the assistant's tool call (``data/parser.py:63``)."""

TARGETS = (
    "prompt", "completion", "messages", "chosen", "rejected", "label", "text", "input",
    "instruction", "output", "system", "history", "context", "response", "conversations", "tools",
    "chat_template_kwargs",
    "answer", "check", "solution", "hint", "reference", "demonstration", "image", "images",
    "query", "positive", "negative", "negatives", "document", "score", "anchor", "sentence1", "sentence2",
    "state", "expected_output", "questions", "scores", "metadata", "metrics", "group_id", "session_id",
)
"""The names a ``columns`` mapping may give a column: TRL's (``prompt`` … ``text``); ``input``,
the context a prompt is about (a passage, a table), joined after the prompt; the recognised
formats' own field names, so a mapping can name a whole format (Alpaca's, Dolly's, ShareGPT's
``conversations`` and its ``system`` and ``tools``); the columns a reward reads (``answer``
and ``check`` for the probe packs' rubrics, ``solution`` for TRL's ``accuracy_reward``);
self-distillation hint columns (``hint``, ``reference``, ``demonstration``, ``solution``); and
TRL's columns of a row's images, ``image`` (one) and ``images`` (a list), so a column of images
under another name is read as them (``--columns photo=image``). Any column may also be named as
itself; a field of another form is still left out (:data:`_TRL_KEYS`)."""

_NOT_JOINED = frozenset(
    {
        "messages", "conversations", "tools", "chat_template_kwargs", "history", "label",
        "image", "images", "expected_output", "questions", "scores", "metadata", "metrics",
    }
)
"""The fields a mapping cannot join several columns into: they hold turns, tools, images or a
label, not text."""

SPLIT_SCHEMA = "actuator.data-split/v1"
"""``split.json``'s schema, written by :func:`write_split` (``actuator data split``,
``actuator train``) and read by :func:`split_parts`."""

SUFFIXES = (".jsonl", ".json", ".csv", ".parquet", ".txt", ".md")
"""The files the data step reads; `recipes/pipeline.py` (a path-shaped `--data`) and the Job
API's pasted-file names (`server/jobs.py`) read this list rather than their own."""

_QA_QUESTION_RE = re.compile(
    r"^\s*(?:[#>*\-]+\s*)?(?:\*\*|__)?(?:Q|Question)(?:\s*\d+)?(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$",
    re.IGNORECASE,
)
_QA_ANSWER_RE = re.compile(
    r"^\s*(?:[#>*\-]+\s*)?(?:\*\*|__)?(?:A|Answer)(?:\s*\d+)?(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$",
    re.IGNORECASE,
)

_PREFERENCE_ALIAS_PAIRS: tuple[tuple[str, str], ...] = (
    ("chosen_response", "rejected_response"),
    ("accepted", "rejected"),
    ("preferred", "dispreferred"),
    ("better", "worse"),
    ("good_response", "bad_response"),
)

_QA_ALIAS_PAIRS: tuple[tuple[str, str], ...] = (
    ("question", "answer"),
    ("query", "response"),
    ("instruction", "output"),
    ("input", "output"),
    ("user", "assistant"),
    ("prompt", "response"),
    ("question", "response"),
    ("query", "answer"),
    ("instruction", "response"),
    ("human", "assistant"),
    ("input", "target"),
    ("source", "target"),
)

_PROMPT_ALIAS_NAMES: tuple[str, ...] = (
    "prompt",
    "question",
    "query",
    "instruction",
    "input",
    "user",
)


_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")


def parse_qa_text(text: str) -> list[dict[str, str]]:
    """Split ``Q:/A:`` or ``Question:/Answer:`` plain-text or Markdown blocks into
    ``prompt-completion`` rows.

    Supports multi-line questions and answers as well as common Markdown wrappers such as
    ``**Q:**`` or ``### Question 1:``. Returns an empty list unless the document as a whole
    follows Q/A structure (no prose preamble before the first question, and single-pair files
    must not trail off into unrelated prose or heading sections) so plain line-per-row text
    files continue to load as ``text`` rows.
    """
    rows: list[dict[str, str]] = []
    state: str | None = None
    q_lines: list[str] = []
    a_lines: list[str] = []
    total_nonblank = 0
    saw_non_qa_heading_after_a = False
    a_saw_blank = False
    a_lines_after_blank = 0

    def _flush() -> None:
        nonlocal q_lines, a_lines
        prompt = "\n".join(q_lines).strip()
        completion = "\n".join(a_lines).strip()
        if prompt and completion:
            rows.append({"prompt": prompt, "completion": completion})
        q_lines = []
        a_lines = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped:
            total_nonblank += 1
        q_match = _QA_QUESTION_RE.match(raw_line)
        if q_match:
            if state == "a":
                _flush()
            else:
                q_lines = []
                a_lines = []
            state = "q"
            a_saw_blank = False
            a_lines_after_blank = 0
            first = q_match.group(1).strip()
            if first:
                q_lines.append(first)
            continue
        a_match = _QA_ANSWER_RE.match(raw_line)
        if a_match and state == "q":
            state = "a"
            a_saw_blank = False
            a_lines_after_blank = 0
            first = a_match.group(1).strip()
            if first:
                a_lines.append(first)
            continue
        if state is None:
            if stripped and not _MD_HEADING_RE.match(raw_line):
                return []
            continue
        if state == "q":
            q_lines.append(raw_line.rstrip())
        elif state == "a":
            if not stripped:
                if a_lines:
                    a_saw_blank = True
                a_lines.append("")
            else:
                if _MD_HEADING_RE.match(raw_line):
                    saw_non_qa_heading_after_a = True
                if a_saw_blank:
                    a_lines_after_blank += 1
                a_lines.append(raw_line.rstrip())

    if state == "a":
        _flush()
    if not rows:
        return []
    if len(rows) == 1:
        if saw_non_qa_heading_after_a:
            return []
        if a_lines_after_blank >= 4 and a_lines_after_blank > total_nonblank * 0.5:
            return []
    return rows


def auto_map_columns(
    columns: Sequence[str], *, prefer: str | None = None
) -> dict[str, str]:
    """Infer a column mapping from common alias names when standard TRL names are absent.

    Recognizes preference aliases (``chosen_response``/``rejected_response``, etc.) and
    prompt-completion aliases (``question``/``answer``, ``query``/``response``,
    ``instruction``/``output``, ``input``/``output``, ``user``/``assistant``,
    ``prompt``/``response``, etc.) case-insensitively while preserving the original column names.
    Never maps an alias onto a target key (``prompt``, ``completion``, ``chosen``, ``rejected``)
    that is already present in ``columns``. Returns ``{}`` when no known alias pair matches.
    """
    existing = set(columns)
    by_lower: dict[str, str] = {}
    for col in columns:
        lower = col.strip().lower()
        if lower not in by_lower or col == lower:
            by_lower[lower] = col

    def _can_map(src: str, target: str) -> bool:
        return src == target or target not in existing

    def _match_preference() -> dict[str, str]:
        for chosen_alias, rejected_alias in _PREFERENCE_ALIAS_PAIRS:
            if chosen_alias in by_lower and rejected_alias in by_lower:
                c_col = by_lower[chosen_alias]
                r_col = by_lower[rejected_alias]
                if not _can_map(c_col, "chosen") or not _can_map(r_col, "rejected"):
                    continue
                mapping: dict[str, str] = {}
                if c_col != "chosen":
                    mapping[c_col] = "chosen"
                if r_col != "rejected":
                    mapping[r_col] = "rejected"
                if "prompt" not in existing:
                    for p_alias in _PROMPT_ALIAS_NAMES:
                        if p_alias in by_lower:
                            p_col = by_lower[p_alias]
                            if p_col not in (c_col, r_col) and _can_map(p_col, "prompt"):
                                if p_col != "prompt":
                                    mapping[p_col] = "prompt"
                                break
                if mapping:
                    return mapping
        return {}

    def _match_qa() -> dict[str, str]:
        for prompt_alias, comp_alias in _QA_ALIAS_PAIRS:
            if prompt_alias in by_lower and comp_alias in by_lower:
                p_col = by_lower[prompt_alias]
                c_col = by_lower[comp_alias]
                if not _can_map(p_col, "prompt") or not _can_map(c_col, "completion"):
                    continue
                mapping: dict[str, str] = {}
                if p_col != "prompt":
                    mapping[p_col] = "prompt"
                if c_col != "completion":
                    mapping[c_col] = "completion"
                if mapping:
                    return mapping
        return {}

    if prefer in ("dpo", "orpo", "simpo", "kto", "reward"):
        return _match_preference() or _match_qa()
    if prefer in ("sft", "distill", "es"):
        return _match_qa() or _match_preference()
    return _match_preference() or _match_qa()

_IMAGE_COLUMNS = ("image", "images")
"""TRL's columns of a row's images (``sft_trainer.py:1052-1054`` at 1.14.2)."""

_IMAGE_TOKEN = re.compile(
    r"[<\[][^<>\[\]\s\\{}]*(?:image|img|vision|media)[^<>\[\]\s\\{}]*[>\]]", re.IGNORECASE
)
"""A placeholder for an image written in a text: a special token, in angle or square brackets
with no space, backslash or brace inside (so no LaTeX group is one), whose name says it stands
for an image, the way processors name the image
tokens they expand (in transformers 5.15.1's ``models/*/processing_*.py``: ``<image>``,
``<|image|>``, ``<|image_pad|>`` inside ``<|vision_start|>``, ``<|image_start|>``, ``[IMG]``,
``<|media_pad|>``, ``<imgpad>``). The data step reads text with no model at hand, so it knows a
placeholder by that name, not by one model's token; a token named otherwise is not seen."""

_ROWS_AT_ONCE = 1000
"""The rows read at a time from a Parquet file or a Hub dataset (:func:`_table_rows`):
``datasets``' own batch (``config.DEFAULT_MAX_BATCH_SIZE``, 1000 at 4.8.5), so that a set's
images are never all in memory."""

_ANSWERS = {
    "prompt-completion": ("completion",),
    "preference": ("chosen", "rejected"),
    "unpaired-preference": ("completion",),
    "prompt-only": (),
}
"""The fields of each shape that hold an answer (an assistant turn in the conversational form)."""


class DataRefusal(ActuatorRefusal, ValueError):
    """The rows cannot be used as declared; the message names the file and the row.

    ``columns`` holds the row's columns when no shape matches them (the one refusal a mapping
    answers, which :func:`preview` reports instead of raising); empty otherwise. That cause is
    the record's ``columns_unknown`` (``actuator.errors.CODES``), with the columns as its facts
    and the data step, where columns are mapped, as its remedy; any other refusal here declares
    its own ``code``, ``facts`` and ``remedies``, as :class:`ActuatorRefusal` takes them."""

    def __init__(
        self,
        message: str,
        *,
        columns: Sequence[str] = (),
        code: str | None = None,
        facts: Mapping[str, Any] | None = None,
        remedies: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if columns:
            code, facts, remedies = "columns_unknown", {"columns": list(columns)}, ({"choose": "data"},)
        super().__init__(message, code=code, facts=facts, remedies=remedies)
        self.columns = tuple(columns)


@dataclass(frozen=True)
class Validated:
    path: Path
    sha256: str
    shape: str
    rows: list[dict[str, Any]]
    unused_columns: tuple[str, ...] = ()
    """The source's columns that are not part of the form the trainer trains on, in the source's
    order. Without a mapping, one outside TRL's key set still rides to a reward; under a mapping,
    only a column it names can ride, and one it does not name is not read at all. Named in the
    preview, ``split.json`` and ``train``'s summary, and on the receipt and the page as "not
    trained on"."""
    read: Mapping[str, str] = field(default_factory=dict)
    """Each field of the form the rows were read as, by the source column read as it
    (``{"prompt": "question", "completion": "answer"}``), in the source's order: what the data
    step actually read, which :func:`preview` returns as ``read``. Empty for a split part, whose
    rows are already in their form."""
    revision_verified: bool = True
    """``False`` only for a Hub dataset whose data string pins a revision, read while the Hub could
    not be asked or ``datasets``' own offline switch was on: ``datasets`` then reads the copy
    already on this computer, which may be another revision (:func:`_load_hub`).
    :func:`write_split` records it, and ``train``'s summary says so."""
    images: int = 0
    """How many of the rows carry images (a non-empty ``images`` list). For a split part read
    back, its record's count, of the rows it was split from: above zero exactly when every row of
    the part holds TRL's ``images`` column, which makes TRL take the set as a vision one
    (``sft_trainer.py:1054`` at 1.14.2), even where this part's own rows hold none."""
    tasks: str | None = None
    """For the shape ``tasks``: the folder of tasks, as the split record holds it (the absolute
    folder TRL's ``HarborSpec`` is given: a Hub task set's snapshot at its resolved commit, or
    the user's folder)."""
    content: str | None = None
    """The SHA-256 of the bytes the rows name as files, the images' or the tasks' folders':
    over each image's own SHA-256, row by row in the rows' order (:func:`_validated`), or over
    each listed task's files, by name and SHA-256, in the list's order (:func:`_task_set`);
    ``None`` for rows that hold everything they are. The kept measurement of the original model
    is keyed on it."""
    digests: tuple[tuple[str, ...], ...] = ()
    """Each row's images' SHA-256, row by row (empty for a row without): from the one read of
    the images that also made :attr:`content`; for a split part read back, from the names the
    split gave the files it holds (:func:`write_split`), with nothing read again. Empty for rows
    that name no images. :func:`write_split` names each image's file in the split by it, and the
    held-out plan's digest of its rows is made from it (:func:`images_digest`)."""
    tables: tuple[tuple[Any, frozenset[str]], ...] = ()
    """Where the images the rows hold by digest are read from again when the split is written
    (:func:`_from_tables`): each table they came from (a Parquet file's path, or the Hub
    dataset as ``datasets`` keeps it on disk) with its columns of images (:func:`_image_sources`).
    Empty for rows whose images are all files."""
    quality: Mapping[str, Any] = field(default_factory=dict)
    """Structural, PII/secrets, and near-duplicate quality summary recorded by :func:`validate`."""
    auto_mapped: Mapping[str, str] = field(default_factory=dict)
    """Rule-based column alias mapping inferred automatically when standard names were absent."""

    @property
    def methods(self) -> tuple[str, ...]:
        return SHAPES[self.shape]


def validate(
    path: str | Path,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
    check_quality: bool = True,
) -> Validated:
    """Read ``path``, read its columns through ``columns`` when given (``{"your column":
    "prompt", ...}``: exactly the columns it names), map every row to one shape by the format
    precedence, the first format ``kind`` (or ``prefer``) trains when one is named, and refuse a
    shape ``kind`` cannot train on (``prefer`` only chooses). A part of a split the data step wrote
    (:func:`write_split`) is read by the shape its ``split.json`` records: its rows are already in
    that form, and telling the format again could read a riding column as a field; its
    :attr:`Validated.images`, :attr:`Validated.tasks` and :attr:`Validated.content` are the
    record's, exactly as :func:`write_split` wrote them (the kept measurement's key holds
    ``content``), and its images' :attr:`Validated.digests` are the names the split gave the
    files it holds. A part that holds no rows (the unseen part of a run that holds nothing
    back) is no dataset, and is refused as one; a reader of a split's parts skips it
    (``heldout._unseen``, ``appliance._iter_run_rows``). Nothing the part names is read again: the
    split holds its images, and a task set's folder is read where it is played.
    A task set's part is named by the task set it splits, the record's ``source.path``
    (:func:`_task_set`), not by its file, so a split of it names that task set again."""
    path = Path(path)
    keys = _image_sources(columns)
    digest, raw = _read(path, keys)
    record = _split_record(path) if not columns else None
    if record is None:
        rows = _validated(path, digest, raw, kind, columns, prefer, base=path.parent)
        held = rows.images and path.suffix.lower() == ".parquet"  # images it may hold as bytes
        result = replace(rows, tables=((path.resolve(), keys),)) if held else rows
    else:
        shape = record["shape"]
        if not raw and record.get(path.stem) == []:  # written empty: the run held nothing back
            raise DataRefusal(
                f"{path}: holds no examples, since the run that wrote this split held none back for "
                f"it; name a file that holds examples"
            )
        if not all(isinstance(row, dict) for row in raw) or not raw:
            raise DataRefusal(f"{path}: a split part whose rows are not the records it wrote")
        if kind is not None and kind not in SHAPES[shape]:
            raise DataRefusal(
                f"{path}: its rows are {shape}, which {list(SHAPES[shape])} train on, not {kind!r}"
            )
        result = Validated(
            Path(record["source"]["path"]) if shape == "tasks" else path,
            digest,
            shape,
            raw,
            tuple(record.get("unused_columns", ())),
            images=record.get("images", 0),
            tasks=record.get("tasks"),
            content=record.get("content"),
            # each file the split holds is named by its bytes' SHA-256 (write_split)
            digests=tuple(
                tuple(Path(file).stem for file in row.get("images") or ()) for row in raw
            )
            if record.get("images")
            else (),
        )
    if check_quality and result.rows:
        from actuator.data.quality import quality_report

        q_summary = quality_report(
            result.rows,
            check_near_duplicates=len(result.rows) <= 5000,
        )
        result = replace(result, quality=q_summary)
    return result


def rows_as_trained(path: str | Path, kind: str | None) -> tuple[list[Any], bool]:
    """``(the rows, whether they carry images)`` of a local file as a run that trains on it is
    given them, read by this module's reader for the file's format, never by assuming one:
    :func:`validate`'s rows, each in the form ``kind`` trains (``prefer``, as
    ``pipeline.plan_held_out`` reads them; a part of a split read back as written). Rows it puts
    in no form it reads are given as they are, as that plan says the run trains on them (TRL's own
    test of their images, an ``image`` or ``images`` column, ``sft_trainer.py:1052-1053``); a file
    not readable as its format at all is refused. Images a Parquet file holds inside it are read
    out only into the split a check writes, so training on the file itself is refused. Read once
    for every reader in a process (the checks before anything is spent, the trainer), and again
    only if the file changes."""
    stat = Path(path).stat()
    return _rows_as_trained(str(path), stat.st_mtime_ns, stat.st_size, kind)


@functools.lru_cache(maxsize=1)
def _rows_as_trained(
    file: str, _changed: int, _size: int, kind: str | None
) -> tuple[list[Any], bool]:
    from actuator.eval.heldout import MIN_SPLIT_ROWS

    path = Path(file)
    try:
        read = validate(path, prefer=kind)
    except DataRefusal as exc:
        if exc.code == "invalid_chat_template_kwargs":
            raise
        raw = _read(path, frozenset())[1]
        if not raw:  # no rows, or a split's part written empty: no dataset, as validate says
            raise
        image_keys = {"image", "images"}
        return raw, any(isinstance(row, dict) and image_keys & row.keys() for row in raw)
    if read.tables:
        raise DataRefusal(
            f"{path}: holds its images inside the file, and a run reads such images from the "
            f"split it writes to hold examples back for its check. Train with the check (leave "
            f"out --no-eval) on {MIN_SPLIT_ROWS} or more examples, or give each image as an image "
            f"file's path"
        )
    return read.rows, read.images > 0


def _iter_raw(path: Path) -> Iterator[Any]:
    """Stream raw records from ``path`` lazily without reading the whole file into memory."""
    suffix = path.suffix.lower()
    if suffix == ".partial":
        raise DataRefusal(
            f"{path}: a generation that did not finish; only a completed one is renamed "
            f"to .jsonl, and a partial one is never a dataset"
        )
    if suffix not in SUFFIXES:
        raise DataRefusal(f"{path}: reads {', '.join(SUFFIXES)} files, not {suffix!r}")
    if suffix == ".parquet":
        try:
            import pyarrow.parquet  # noqa: F401 - refused here by name; read in _table_rows
        except ImportError:
            raise DataRefusal(
                f"{path}: Parquet needs pyarrow, which comes with the trl extra: "
                f"{install_command('trl')}"
            ) from None
        for row in _table_rows(path):
            yield _unfilled(row)
        return
    if suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    yield dict(row)
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
        return
    if suffix in (".txt", ".md"):
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
        qa_rows = parse_qa_text(text)
        if qa_rows:
            yield from qa_rows
            return
        for line in text.splitlines():
            if line.strip():
                yield {"text": line}
        return
    try:
        with path.open("r", encoding="utf-8-sig", newline="\n") as stream:
            if suffix == ".json":
                first = ""
                while True:
                    ch = stream.read(1)
                    if not ch:
                        break
                    if not ch.isspace():
                        first = ch
                        break
                stream.seek(0)
                if first == "[":
                    try:
                        parsed = json.load(stream)
                    except ValueError as exc:
                        raise DataRefusal(
                            f"{path}: is not a JSON array of records: {exc}"
                        ) from None
                    if isinstance(parsed, list):
                        yield from parsed
                    return
            number = 0
            for raw_line in stream:
                line = raw_line.rstrip("\n")
                if not line.strip():
                    continue
                number += 1
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise DataRefusal(f"{path}: row {number} is not JSON: {exc}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None


_CANONICAL_TRL_KEYS = (
    frozenset(("prompt", "completion")),
    frozenset(("prompt", "chosen", "rejected")),
    frozenset(("prompt", "completion", "label")),
    frozenset(("messages",)),
    frozenset(("text",)),
    frozenset(("prompt",)),
)


def iter_rows_as_trained(path: str | Path, kind: str | None) -> Iterator[Any]:
    """Stream rows from a local file lazily in the form ``kind`` trains, matching
    :func:`rows_as_trained` without materializing the whole file in memory.

    A part of a split written by the data step (verified via :func:`_split_record`) is already in
    TRL's JSON Lines form and streams directly; any other supported format (JSONL, JSON array,
    CSV, Parquet, plain text) streams through :func:`_map` while preserving non-empty ``image`` /
    ``images`` columns, falling back to raw rows where no format matches."""
    target = Path(path)
    if _split_record(target) is not None:
        try:
            with target.open("r", encoding="utf-8-sig", newline="\n") as stream:
                for raw_line in stream:
                    line = raw_line.rstrip("\n")
                    if line.strip():
                        yield json.loads(line)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise DataRefusal(f"{target}: cannot be read as JSON Lines: {exc}") from None
        return
    for number, row in enumerate(_iter_raw(target), start=1):
        if not isinstance(row, dict):
            yield row
            continue
        keys = row.keys()
        if keys in _CANONICAL_TRL_KEYS and (
            "label" not in row or isinstance(row["label"], bool)
        ) and (
            "messages" not in row or _role_turns(row["messages"])
        ) and (
            "chosen" not in row or _conversational(row["prompt"]) == _conversational(row["chosen"])
        ):
            yield row
            continue
        try:
            row_keys = list(row)
            row_key_set = set(row_keys)
            native = [entry for entry in _FORMATS if entry[2] <= row_key_set]
            only_prompt = len(native) == 1 and native[0][0] == "prompt-only"
            inferred = (
                auto_map_columns(row_keys, prefer=kind)
                if (not native or (only_prompt and kind not in ("grpo", "es")))
                else {}
            )
            if inferred:
                read_row = {inferred.get(k, k): v for k, v in row.items()}
                origin_map = {inferred.get(k, k): k for k in row}
            else:
                read_row = row
                origin_map = {k: k for k in row}
            _, mapped, _ = _map(read_row, target, number, kind, origin_map)
            for col in _IMAGE_COLUMNS:
                if row.get(col) not in (None, "", []):
                    mapped[col] = row[col]
            yield mapped
        except DataRefusal:
            yield row


def images_digest(digests: Sequence[Sequence[str]]) -> str:
    """The SHA-256 of the images rows name, from each row's images' SHA-256
    (:attr:`Validated.digests`): over the image-carrying rows' lists, in the rows' order
    (:attr:`Validated.content`'s rule)."""
    return _sha256_json([list(row) for row in digests if row])


def _tasks_content(listed: Sequence[Mapping[str, Any]]) -> str:
    """The SHA-256 over each listed task's files (``HarborSpec``'s listing, ``task_dir``), by
    their names under the folder of tasks and their bytes, in the list's order: a task set's
    :attr:`Validated.content`."""
    files = []
    for task in listed:
        task_dir = Path(task["task_dir"])
        names = sorted(
            (file.relative_to(task_dir.parent).as_posix(), file)
            for file in task_dir.rglob("*")
            if file.is_file()
        )
        files += [[name, _file_sha256(file)] for name, file in names]
    return _sha256_json(files)


def _split_record(path: Path) -> dict[str, Any] | None:
    """The ``split.json`` beside a split part the data step wrote (``train``, ``dev`` or
    ``unseen``), or ``None`` for any other file."""
    record = path.parent / "split.json"
    if path.name not in ("train.jsonl", "dev.jsonl", "unseen.jsonl") or not record.is_file():
        return None
    try:
        written = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(written, dict) or written.get("schema") != SPLIT_SCHEMA:
        return None
    return written if written.get("shape") in SHAPES else None


def _validated(
    path: Path,
    digest: str,
    raw: list[Any],
    kind: str | None,
    columns: Mapping[str, str] | None,
    prefer: str | None = None,
    *,
    base: Path | None = None,
) -> Validated:
    """:func:`validate`'s reading of ``raw``, ``path``'s rows (``digest``, the source's
    :attr:`Validated.sha256`): each mapped to its one form, with its images read and checked
    (:func:`_image_entries`, :func:`_placed`, :func:`_image`) from ``base``, the data file's
    folder, for a relative path (``None`` for a Hub dataset, which is in no folder here)."""
    if not raw:
        raise DataRefusal(f"{path}: contains no rows")
    rename = _checked_columns(columns or {}, path)
    auto_mapped: dict[str, str] = {}
    parts: dict[str, list[str]] = {}  # a mapping's source -> the columns it reads
    if rename:  # a named column a row lacks is absent there (datasets' JSON loader: null)
        found = list(dict.fromkeys(key for row in raw if isinstance(row, dict) for key in row))
        parts = {source: _parts(source, found) for source in rename}
        missing = [name for source in rename for name in parts[source] if name not in found]
        if missing:  # no row has it: a misspelt name
            raise DataRefusal(
                f"{path}: has no column {', '.join(missing)} (its columns: {', '.join(found)})"
            )
    else:
        found = list(dict.fromkeys(key for row in raw if isinstance(row, dict) for key in row))
        found_set = set(found)
        native = [entry for entry in _FORMATS if entry[2] <= found_set]
        effective_prefer = prefer or kind
        only_prompt = len(native) == 1 and native[0][0] == "prompt-only"
        if not native or (only_prompt and effective_prefer not in ("grpo", "es")):
            inferred = auto_map_columns(found, prefer=effective_prefer)
            if inferred:
                auto_mapped = inferred
    shape, rows, unused, fields = None, [], {}, {}
    pictured: dict[str, str] = {}  # an image column read (image, images) -> its source column
    digests: list[tuple[str, ...]] = []  # each row's images' SHA-256s (none: empty), in order
    for number, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise DataRefusal(f"{path}: row {number} is not a record of named fields")
        row = _plain(row)
        if rename:  # in the source's order, by each source's first column the row has
            order = list(row)
            present = [(source, names) for source, names in parts.items()
                       if any(name in row for name in names)]
            present.sort(key=lambda item: min(order.index(n) for n in item[1] if n in row))
            read = {
                rename[source]: _joined_columns(row, names, path, number, source)
                for source, names in present
            }
            origin = {target: source for source, target in rename.items()}
        elif auto_mapped:
            read = {}
            origin = {}
            for key, value in row.items():
                target = auto_mapped.get(key, key)
                read[target] = value
                origin[target] = key
        else:
            read, origin = row, {key: key for key in row}
        blank: set[str] = set()
        if "tools" in read and not read["tools"]:
            blank.add(origin["tools"])
            read = {key: value for key, value in read.items() if key != "tools"}
        if "chat_template_kwargs" in read and read["chat_template_kwargs"] in (None, "", {}):
            blank.add(origin["chat_template_kwargs"])
            read = {key: value for key, value in read.items() if key != "chat_template_kwargs"}
        source = row if rename else None
        row_shape, mapped, used = _map(read, path, number, prefer or kind, origin, source)
        fields.update((target, origin[target]) for target in read if target in used)
        taken = {
            name for target in used for name in parts.get(origin[target], [origin[target]])
        } | blank
        unused.update(dict.fromkeys(key for key in row if key not in taken))
        if shape is not None and row_shape != shape:
            raise DataRefusal(
                f"{path}: row {number} is {row_shape} and the rows before it are {shape}; "
                f"one file trains one method, so split the file"
            )
        shape = row_shape
        entries = _image_entries(read, path, number)
        pictured.update((key, origin[key]) for key in ("image", "images") if key in read)
        if entries:
            _placed(mapped, row_shape, len(entries), path, number)
            files = [_image(entry, base, path, number, at) for at, entry in enumerate(entries, 1)]
            mapped["images"] = [file for file, _ in files]
        digests.append(tuple(sha for _, sha in files) if entries else ())
        rows.append(mapped)
    validate_chat_template_kwargs_rows(rows, source=path)
    pictures = sum(1 for row in digests if row)
    if pictures and shape == "text" and not _marked(rows, digests, path):
        shape = "prompt-completion"  # no text says where its images go: image -> text pairs
        rows = [_paired(row, len(shas)) for row, shas in zip(rows, digests, strict=True)]
        for number, (mapped, shas) in enumerate(zip(rows, digests, strict=True), start=1):
            if shas:
                _placed(mapped, shape, len(shas), path, number)
    if pictures:  # in turns, where TRL's vision path places images (conversational), and
        rows = [conversational(row, shape) for row in rows]  # TRL's column on every row: an
        for number, mapped in enumerate(rows, start=1):  # empty list where a row has none,
            # which its vision path places too
            if "images" not in mapped:
                _placed(mapped, shape, 0, path, number)
                mapped["images"] = []
        fields.update(pictured)
        unused = {key: None for key in unused if key not in pictured.values()}
    if kind is not None and kind not in SHAPES[shape]:
        unread = f"; not trained on: {', '.join(unused)}" if unused else ""
        raise DataRefusal(
            f"{path}: its rows are {shape}, which {list(SHAPES[shape])} train on, not "
            f"{kind!r}{unread}. Name the columns to read with --columns"
        )
    return Validated(
        path,
        digest,
        shape,
        rows,
        tuple(unused),
        fields,
        images=pictures,
        content=images_digest(digests) if pictures else None,
        digests=tuple(digests) if pictures else (),
        auto_mapped=auto_mapped,
    )


def _marked(
    rows: Sequence[Mapping[str, Any]], digests: Sequence[Sequence[str]], path: Path
) -> bool:
    """Whether ``text`` rows that carry images (``digests``, each row's images) mark in their
    text where the images go, an image placeholder (:data:`_IMAGE_TOKEN`) in every such row's
    text, so that they keep their meaning as text holding the model's own image tokens; ``False``
    where none does, so that they are image -> text pairs (:func:`_paired`). One file trains one
    way: a set where some texts mark their images and others do not is refused, naming one of
    each."""
    marks = [
        (number, _IMAGE_TOKEN.search(row["text"]) if isinstance(row["text"], str) else None)
        for number, (row, shas) in enumerate(zip(rows, digests, strict=True), start=1)
        if shas
    ]
    marked = next(((n, mark) for n, mark in marks if mark), None)
    unmarked = next((n for n, mark in marks if not mark), None)
    if marked and unmarked:
        raise DataRefusal(
            f"{path}: row {marked[0]}'s text marks where its images go ({marked[1].group()}) and "
            f"row {unmarked}'s does not, and one file trains one way: mark every row's images in "
            f"its text, or none (a text with no mark is trained as the answer to its images)"
        )
    return marked is not None


def _paired(row: dict[str, Any], count: int) -> dict[str, Any]:
    """A ``text`` row carrying ``count`` images, in a set whose texts mark no image's place
    (:func:`_marked`), as the image -> text pair it is, in TRL's conversational
    prompt-completion form: a user turn holding the images, one ``{"type": "image"}`` each, the
    places TRL fills with them in order (``prepare_multimodal_messages``, ``data_utils.py:
    98-122`` at 1.14.2; its vision collator takes such a prompt, ``sft_trainer.py:709-712``), and
    the text as the assistant's answer. A row without images in that set has a user turn with
    none. Every other column rides along as it did. An instruction for every row is the system
    prompt (:func:`with_system_prompt`)."""
    return {
        "prompt": [{"role": "user", "content": [{"type": "image"} for _ in range(count)]}],
        "completion": [{"role": "assistant", "content": row["text"]}],
        **{key: value for key, value in row.items() if key != "text"},
    }


def _image_sources(columns: Mapping[str, str] | None) -> frozenset[str]:
    """The source columns read as a row's images: ``image`` and ``images``, or, under a
    ``columns`` mapping (which reads exactly the columns it names), each column it names as one
    of them."""
    if not columns:
        return frozenset(_IMAGE_COLUMNS)
    return frozenset(source for source, target in columns.items() if target in _IMAGE_COLUMNS)


def _image_entries(row: Mapping[str, Any], path: Path, number: int) -> list[Any]:
    """A row's image entries as its source gives them: its ``images`` list, or its one ``image``
    as a list of one (what TRL's vision collator makes of it, ``sft_trainer.py:656-659`` at
    1.14.2); empty for a row with none (an empty list, a null, an empty CSV cell). A row with
    both is refused: that collator would put the one ``image`` in place of the list."""
    one = None if row.get("image") in (None, "") else row["image"]
    several = None if row.get("images") in (None, "", []) else row["images"]
    if one is not None and several is not None:
        raise DataRefusal(
            f"{path}: row {number} has both an image and an images column, and training would "
            f"read the one image in place of the list; give all of the row's images in images"
        )
    if several is not None and not isinstance(several, list):
        raise DataRefusal(
            f"{path}: row {number}'s images is not a list; give a list of images, or one image "
            f"in a column named image"
        )
    return [one] if one is not None else list(several or ())


def _placed(row: Mapping[str, Any], shape: str, count: int, path: Path, number: int) -> None:
    """Refuse a row of ``shape`` with ``count`` images (in its TRL form, :func:`_map`; 0 for a
    row without, in a set with images, which TRL's vision path reads too) where TRL's vision
    training would fail on it or train on something else than it says. That
    training takes language-modeling and prompt-completion rows (its collator,
    ``sft_trainer.py:643-653`` at 1.14.2) and renders no tools (``:668``, ``:713``), so a row
    with tools and images is refused. Turns are placed by ``prepare_multimodal_messages``
    (``data_utils.py:75-107``): the images go, in order, before the first user turn whose
    content is text, else into each ``{"type": "image"}`` of a turn's content (a tool turn's is
    never read), and their number must equal the places, or TRL raises; a completion takes
    none (``sft_trainer.py:712``). An image given inside a turn is not one of the row's images
    (TRL hands the processor ``images`` alone, ``:659``, ``:677-679``), so it is refused, as are
    roles that function refuses. A text prompt is put into a user turn once the set is read
    (:func:`conversational`), where the images always have their place. A ``text`` row is not
    checked: in a set whose texts mark
    their images (:func:`_marked`), they hold the model's own image tokens, which no rule here can
    count; any other set of ``text`` rows with images becomes pairs (:func:`_paired`), checked as
    such."""
    if shape not in ("messages", "prompt-completion"):
        return
    if row.get("tools"):
        raise DataRefusal(
            f"{path}: row {number} has tools, and training on rows with images shows a model "
            f"no tools; leave out the tools, or the images"
        )
    places = {"messages": count} if shape == "messages" else {"prompt": count, "completion": 0}
    for key, given in places.items():
        turns = row[key]
        if not isinstance(turns, list):  # a text prompt or completion: put in a turn later
            continue
        room, opened = 0, False
        for turn in turns:
            role = turn.get("role") if isinstance(turn, dict) else None
            content = turn.get("content") if isinstance(turn, dict) else None
            if role not in ("system", "user", "assistant", "tool"):
                raise DataRefusal(
                    f"{path}: row {number} has a turn whose role is {role!r}, and training on "
                    f"rows with images reads the roles system, user, assistant and tool only"
                )
            if role == "user" and isinstance(content, str) and not opened:
                room, opened = room + given, True
            elif role != "tool" and isinstance(content, list):
                for part in content:
                    if not (isinstance(part, dict) and part.get("type") == "image"):
                        continue
                    if "image" in part:
                        raise DataRefusal(
                            f"{path}: row {number} gives an image inside a turn, and training "
                            f"reads a row's images from its images list alone; put that image's "
                            f'path there, in order, and leave {{"type": "image"}} in its place'
                        )
                    room += 1
        if key == "completion" and room:
            raise DataRefusal(
                f'{path}: row {number}\'s completion holds {{"type": "image"}}, and an answer '
                f"holds no image; put the image's place in the prompt"
            )
        if room != given:
            raise DataRefusal(
                f"{path}: row {number} has {count} image{'s' * (count != 1)} and its turns have "
                f"room for {room}: the images go, in order, before the first user turn's text, "
                f'or into each {{"type": "image"}} of a turn; give one image for each place'
            )


def _image(entry: Any, base: Path | None, path: Path, number: int, at: int) -> tuple[Any, str]:
    """``(the entry the row keeps, the SHA-256 of the image's bytes)`` for a row's image ``at``
    (from 1). An image its table holds as bytes was checked as its row was read, and is kept as
    its digest (:func:`_in_table`). Otherwise the entry is the path of an image file, absolute or
    relative to ``base`` (the data file's folder; ``None`` for a Hub dataset), or ``datasets``'
    record of an image by its file alone (``{"bytes": None, "path": ...}``, decoded from that
    path, 4.8.5 ``features/image.py:169-175``), kept as its absolute path: the file exists and
    Pillow opens it as an image, as the ``datasets`` image feature opens a path
    (``PIL.Image.open``, ``features/image.py:175``). Opening reads the file's header; nothing is
    decoded. Refused otherwise, naming the row, the entry and the fix."""
    what = f"{path}: row {number}'s image {at}"
    if isinstance(entry, Mapping) and set(entry) == {"sha256", "suffix"}:  # held in its table
        return entry, entry["sha256"]
    if isinstance(entry, Mapping) and entry.get("bytes") is None and entry.get("path"):
        entry = entry["path"]
    if not isinstance(entry, str) or not entry:
        raise DataRefusal(
            f"{what} is neither an image file's path nor an image's bytes (it holds "
            f"{type(entry).__name__}); give each image as its file's path, absolute or relative "
            f"to the data file's folder, or leave the column out by naming the columns to read "
            f"with --columns"
        )
    file = Path(entry).expanduser()
    if not file.is_absolute():
        if base is None:
            raise DataRefusal(
                f"{what}, {entry}, is a relative path, and a Hub dataset has no folder on this "
                f"computer to read it from; give it as an absolute path"
            )
        file = base / file
    file = file.resolve()
    try:
        sha = _file_sha256(file)
    except OSError as exc:
        raise DataRefusal(
            f"{what}, {entry}, cannot be read at {file}: {exc.strerror or exc}. A relative path "
            f"is read from the data file's folder; give the image's path from there, or an "
            f"absolute one"
        ) from None
    _opens(file, f"{what}, {file},", path, number)
    return str(file), sha


def _opens(image: Path | io.BytesIO, what: str, path: Path, number: int) -> None:
    """Refuse an image (a file, or the bytes a table holds) that Pillow does not open, as the
    ``datasets`` image feature opens one (``PIL.Image.open``, 4.8.5 ``features/image.py:175``,
    ``:192``), ``what`` naming it. Opening reads the header; nothing is decoded. Pillow comes with
    the trl extra (TRL's own ``vlm`` extra), imported here."""
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise DataRefusal(
            f"{path}: row {number} names images, and opening them needs Pillow, which comes "
            f"with the trl extra: {install_command('trl')}"
        ) from None
    try:
        Image.open(image).close()
    except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise DataRefusal(
            f"{what} is not an image Pillow opens ({exc}); give an image Pillow opens, such as a "
            f"PNG or a JPEG"
        ) from None


def _in_table(
    row: dict[str, Any], keys: Collection[str], source: str | Path, number: int
) -> dict[str, Any]:
    """``row``, row ``number`` of ``source`` (a Parquet file or a Hub dataset) as read, with each
    image its columns ``keys`` (:func:`_image_sources`) hold as bytes (``datasets``' storage of
    an image, ``{"bytes", "path"}``, 4.8.5 ``features/image.py:92``) checked (:func:`_opens`) and
    kept as its digest, ``{"sha256": ..., "suffix": ...}`` (the suffix of the image's own name):
    the bytes stay in the table, which :func:`write_split` reads again to write each image the
    split holds, once, into the split (:func:`_from_tables`). An ``image`` or ``images`` column a
    mapping does not read is never read, so its bytes are not kept. An image given by its file,
    and every other column, is left as it is; nothing is decoded or written."""

    def bytes_of(entry: Any) -> Any:
        data = entry.get("bytes") if isinstance(entry, Mapping) else None
        return data if isinstance(data, bytes | bytearray) else None

    def held(entry: Any, at: int) -> Any:
        data = bytes_of(entry)
        if data is None:
            return entry
        _opens(io.BytesIO(data), f"{source}: row {number}'s image {at}", Path(source), number)
        return {"sha256": hashlib.sha256(data).hexdigest(), "suffix": _suffix(entry.get("path"))}

    for key in {*_IMAGE_COLUMNS, *keys}:
        value = row.get(key)
        entries = value if isinstance(value, list) else [value]
        if key not in keys:  # not read under the mapping
            if any(bytes_of(entry) is not None for entry in entries):
                row[key] = None
        elif value is not None:
            held_entries = [held(entry, at) for at, entry in enumerate(entries, start=1)]
            row[key] = held_entries if isinstance(value, list) else held_entries[0]
    return row


def _table_rows(table: Any) -> Iterator[dict[str, Any]]:
    """The rows of ``table`` as it holds them, :data:`_ROWS_AT_ONCE` at a time: a Parquet file's
    (``pyarrow.parquet.ParquetFile.iter_batches``, without threads: arrow's thread pool can hang
    interpreter exit under load, and the Job API starts each job as ``python -m actuator.cli``),
    or a ``datasets.Dataset``'s as ``Dataset.to_list`` gives them (Arrow's own values, an image
    column's ``{"bytes", "path"}`` undecoded, 4.8.5 ``arrow_dataset.py:5399-5422``; a contiguous
    ``select`` is a slice of the table, ``:4416-4419``). A Parquet file that cannot be opened is
    refused as such."""
    if not isinstance(table, Path):
        for start in range(0, len(table), _ROWS_AT_ONCE):
            yield from table.select(range(start, min(start + _ROWS_AT_ONCE, len(table)))).to_list()
        return
    import pyarrow
    import pyarrow.parquet

    try:
        stream = pyarrow.parquet.ParquetFile(table)
    except (OSError, pyarrow.ArrowException) as exc:
        raise DataRefusal(f"{table}: cannot be read as a Parquet file: {exc}") from None
    with stream:
        for batch in stream.iter_batches(batch_size=_ROWS_AT_ONCE, use_threads=False):
            yield from batch.to_pylist()


def _image_sha(image: Any) -> str:
    """The SHA-256 of a row's image: its digest where its table holds it (:func:`_in_table`), else
    its file's bytes."""
    return image["sha256"] if isinstance(image, Mapping) else _file_sha256(image)


def _suffix(name: Any) -> str:
    """The suffix of an image's own name (``.png``), lowercased, kept in the name of the file its
    bytes go to; none where the name has none, or one that is not letters and digits. A reader
    tells an image's format from its bytes (Pillow), never from this."""
    suffix = Path(name).suffix.lower() if isinstance(name, str) else ""
    return suffix if suffix[1:].isalnum() else ""


def _written(file: Path, write: Callable[[Path], Any]) -> None:
    """Write ``file`` unless it is there: ``write`` fills a name of this process's beside it,
    which is then renamed into place (``os.replace``), so no reader meets a part-written file.
    Its name is the SHA-256 of what it holds, so a file of that name is already the one."""
    if file.is_file():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    staged = file.with_name(f".{file.name}.{os.getpid()}")
    try:
        write(staged)
        os.replace(staged, file)
    finally:
        staged.unlink(missing_ok=True)


def _file_sha256(path: str | Path) -> str:
    """The SHA-256 of a file's bytes, read in chunks (``hashlib.file_digest``)."""
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha256_json(value: Any) -> str:
    """``sha256:`` and the SHA-256 of ``value`` as JSON: one digest over a list of digests (and
    names), each unambiguous where its items are."""
    return "sha256:" + hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    """``row`` as the JSON the data step writes: a value JSON cannot hold (a Parquet or Hub
    date, bytes) becomes its text, as :func:`hub_rows` already digests it."""
    return json.loads(json.dumps(row, default=str))


def _parts(source: str, columns: Sequence[str]) -> list[str]:
    """The columns a mapping's source names: ``question+context`` several, joined into one
    field; a column whose own name holds a ``+`` is itself."""
    return [source] if source in columns or "+" not in source else source.split("+")


def _joined_columns(
    row: Mapping[str, Any], names: Sequence[str], path: Path, number: int, source: str
) -> Any:
    """A source's value: its one column's, or its columns' text joined by a blank line in the
    order named (the alpaca rule's join), each column the row has and holds text."""
    if len(names) == 1:
        return row[names[0]]
    texts = []
    for name in names:
        value = row.get(name)
        if isinstance(value, (list, dict)):
            raise DataRefusal(
                f"{path}: row {number}'s {name} is not text, so it cannot be joined into "
                f"{source}; join only columns that hold text"
            )
        if value not in (None, ""):
            texts.append(str(value))
    return "\n\n".join(texts)


def parse_columns(text: str) -> dict[str, str]:
    """``--columns instruction=prompt,output=completion`` as ``{"instruction": "prompt", ...}``;
    ``question+context=prompt`` joins several columns into one field, by a blank line."""
    mapping: dict[str, str] = {}
    for pair in text.split(","):
        source, equals, target = (part.strip() for part in pair.partition("="))
        if not (source and equals and target):
            raise DataRefusal(
                f"--columns {text!r}: write each column as YOUR_COLUMN=NAME, separated by commas, "
                f"for example --columns question=prompt,answer=completion"
            )
        if source in mapping:
            raise DataRefusal(f"--columns {text!r}: {source!r} is named twice")
        mapping[source] = target
    return mapping


def _checked_columns(columns: Mapping[str, str], path: Path) -> dict[str, str]:
    """The mapping, refused where a column is given a name the formats do not read (other than
    its own) or two columns would become one."""
    unknown = sorted(
        target for source, target in columns.items() if target not in (*TARGETS, source)
    )
    if unknown:
        raise DataRefusal(
            f"{path}: a column can be named one of {', '.join(TARGETS)}, or named as itself; "
            f"{', '.join(unknown)} is not one of them"
        )
    unjoinable = sorted(
        f"{source}={target}"
        for source, target in columns.items()
        if "+" in source and target in _NOT_JOINED
    )
    if unjoinable:
        raise DataRefusal(
            f"{path}: {', '.join(unjoinable)} joins several columns into a field that is not "
            f"text ({', '.join(sorted(_NOT_JOINED))}); join columns into a text field such as "
            f"prompt or completion"
        )
    twice = sorted({t for t in columns.values() if list(columns.values()).count(t) > 1})
    if twice:
        raise DataRefusal(f"{path}: two of your columns are named {', '.join(twice)}")
    return dict(columns)


def conversational(row: dict[str, Any], shape: str) -> dict[str, Any]:
    """``row``, of the data step's ``shape``, in TRL's conversational form (the six forms of
    ``trl.data_utils.apply_chat_template``, ``data_utils.py:214-223``): a text ``prompt`` as one
    user turn, each text answer (``completion``, ``chosen``, ``rejected``) as one assistant turn.
    Fields already in turns, and the other fields, are kept as they are; ``text`` rows (no
    roles), ``messages`` rows (turns already) and a task set's rows (its instructions are its
    tasks' own) are returned unchanged.

    Every other row keeps the form it was given in, and every reader reads it so: TRL trains a
    text prompt and its answers as text and turns through the chat template (``sft_trainer.py:
    1552-1615`` at 1.14.2; DPO's, KTO's and GRPO's preparation alike), and the gate scores each
    row in that form. The data step writes rows in turns only where turns are what trains: a
    set whose rows carry images (:func:`_validated`), since TRL places images in turns
    (``prepare_multimodal_messages``) and refuses them beside a text prompt
    (``grpo_trainer.py:2476-2482``, ``distillation_trainer.py:1571-1577``), and a declared
    system prompt (:func:`with_system_prompt`). The Mac engine's trainers frame every row but
    plain text themselves (mlx-lm ``tuner/datasets.py:87-131``), and its rows are written in
    their forms through this function (``adapters.mlx``). The TRL engines put text prompts and
    their answers (prompt-completion, preference, unpaired preference, and prompt-only rows) in
    turns through this function as they load the rows, on a model with a chat template whose
    prompts were not already written with its markup, and the gate scores them so
    (``appliance.frames_as_chat``)."""
    if shape in ("text", "messages", "tasks"):
        return row
    if shape in ("retrieval-pairs", "scored-pairs"):
        raise DataRefusal(
            f"System prompts do not apply to {shape} rows (embedding/reranker datasets use "
            "--query-prefix / --document-prefix instead)."
        )
    if shape in ("decision", "router-traces"):
        raise DataRefusal(
            f"System prompts do not apply to {shape} rows (specialist workflows format their own "
            "question or routing prompts directly)."
        )
    if shape not in _ANSWERS:
        raise ValueError(f"{shape!r} is not one of the data step's shapes ({', '.join(SHAPES)})")
    out = dict(row)
    if isinstance(row.get("prompt"), str):
        out["prompt"] = [{"role": "user", "content": row["prompt"]}]
    for key in _ANSWERS[shape]:
        if isinstance(row.get(key), str):
            out[key] = [{"role": "assistant", "content": row[key]}]
    return out


def hub_parts(data: str) -> tuple[str, str | None, str, str | None]:
    """``(name, config, split, revision)`` of the one documented Hub data string,
    ``owner/name[/config[/split]][@revision]``: the Hub's own viewer path
    (``huggingface.co/datasets/openai/gsm8k/viewer/main/train`` is ``openai/gsm8k/main/train``);
    no configuration means the dataset's default one, no split ``train``. ``datasets.load_dataset
    (name, config, split=split, revision=revision)`` reads it (:func:`hub_rows`; the TRL
    adapter's dataset loader)."""
    from actuator.recipes.schema import hub_source

    path, revision = hub_source(data)
    parts = path.split("/")
    if len(parts) > 4 or not all(parts):
        raise DataRefusal(
            f"{data}: a Hugging Face Hub dataset is named owner/name, optionally followed by "
            f"/config and /split and then @revision, for example openai/gsm8k/main/train@<revision>"
        )
    repo = "/".join(parts[:2])
    config = parts[2] if len(parts) > 2 else None
    return repo, config, parts[3] if len(parts) > 3 else "train", revision


def load_hub(data: str) -> datasets.Dataset:
    """The one Hub dataset loader: the ``datasets.Dataset`` the data string names
    (:func:`hub_parts`), read with ``datasets.load_dataset(name, config, split=...,
    revision=...)``, after the split's name is checked against the Hub's metadata
    (``datasets.get_dataset_split_names``, which reads the dataset's split list, not its rows,
    ``inspect.py:279-304`` in datasets 4.8.5 and 5.0.1), so a split it does not have is refused
    with the splits it has before anything downloads. Every failure of the fetch is one plain
    refusal: ``errors.plain_error``'s sentence where it names the
    failure (gated or private, not found, offline without the cache, the network, a full disk),
    else the library's own message with the name, network and disk advice; caught whatever its
    class, since a transfer that fails mid-way arrives as a builtin ``RuntimeError`` (hf_xet).

    First, before any ``datasets`` call, huggingface_hub's own access check
    (``HfApi.auth_check(name, repo_type="dataset")``, ``hf_api.py:11946-12019`` in 1.27.0) asks
    the Hub whether this dataset can be read: its refusal keeps its class
    (``GatedRepoError``, ``RepositoryNotFoundError``), which ``datasets`` drops when it re-raises
    its own summary error ``from None`` (5.0.1 ``load.py:1200-1215``, 4.8.5 ``:1192-1207``).
    ``dataset_info`` would not do: the Hub answers it for a gated dataset. The Hub's refusal (an
    HTTP error below 500) is the refusal at once. When the Hub cannot be asked (offline mode, no
    network, a server error), ``datasets`` reads the copy already downloaded, and if that fails
    too the sentence for the Hub's own error names why, where the library's error no longer can.
    Both libraries are the trl extra's (``datasets`` requires ``huggingface_hub``), imported
    here."""
    return _load_hub(data)[0]


def _load_hub(data: str) -> tuple[datasets.Dataset, bool]:
    """:func:`load_hub`'s dataset, and whether its pinned revision is the one read: ``False`` only
    when the data string pins a revision and either the Hub could not be asked or ``datasets``' own
    offline switch is on (``datasets.config.HF_HUB_OFFLINE``, which ``HF_DATASETS_OFFLINE`` sets
    alone: 5.0.1 ``config.py:214-216``, 4.8.5 ``:212-214``), since
    ``datasets`` then reads the newest copy it holds whatever the pin (its cached fallback takes no
    revision, 5.0.1 ``load.py:802-841``, 4.8.5 ``:792-831``). A request of
    ``datasets`` that fails after the access check answered also falls back to that copy, with no
    public signal of it: a known limit."""
    name, config, part, revision = hub_parts(data)
    datasets = _hub_libraries(data)
    subject = f"the dataset {name}"
    unasked = _hub_access(data, name)
    try:
        splits = datasets.get_dataset_split_names(name, config_name=config, revision=revision)
    except Exception as exc:  # noqa: BLE001 - the fetch's every failure, by the one rule
        raise _fetch_refused(data, exc, subject, unasked) from None
    if part not in splits:
        where = f"{name}/{config or 'default'}"
        raise DataRefusal(
            f"{data}: the dataset has no split {part!r}; its splits are {', '.join(splits)}. "
            f"Name one after the configuration, for example {where}/{splits[0]}"
            if splits
            else f"{data}: the Hub lists no splits for this dataset"
        )
    try:
        dataset = datasets.load_dataset(name, name=config, revision=revision, split=part)
    except Exception as exc:  # noqa: BLE001 - the fetch's every failure, by the one rule
        raise _fetch_refused(data, exc, subject, unasked) from None
    cached = unasked is not None or datasets.config.HF_HUB_OFFLINE  # datasets may read its copy
    return dataset, revision is None or not cached


def dataset_parts(dataset: str, *, revision: str | None = None) -> list[dict[str, Any]]:
    """Each configuration of the Hub dataset ``dataset`` (``owner/name``) with its splits, in
    the Hub's order, ``[{"name": config, "splits": [split, ...]}]``: what the data string's
    ``/config/split`` may name (:func:`hub_parts`), for the web app's choice of a part. Read from
    the Hub's metadata, not the rows (``datasets.get_dataset_config_names`` and
    ``get_dataset_split_names``, ``inspect.py:109``, ``:295``, datasets 4.8.5), behind
    :func:`load_hub`'s access check and its plain refusals (a gated, private or missing dataset,
    the Hub out of reach, offline without the copy), with their codes (``actuator.errors``)."""
    data = dataset if revision is None else f"{dataset}@{revision}"
    name, config, _part, revision = hub_parts(data)
    if config is not None:
        raise DataRefusal(
            f"{dataset}: name the dataset alone, owner/name; its configurations and splits are "
            f"what this lists"
        )
    datasets = _hub_libraries(data)
    unasked = _hub_access(data, name)
    try:
        return [
            {
                "name": each,
                "splits": list(
                    datasets.get_dataset_split_names(name, config_name=each, revision=revision)
                ),
            }
            for each in datasets.get_dataset_config_names(name, revision=revision)
        ]
    except Exception as exc:  # noqa: BLE001 - the fetch's every failure, by the one rule
        raise _fetch_refused(data, exc, f"the dataset {name}", unasked) from None


def _hub_libraries(data: str) -> Any:
    """``datasets``, with its ``config`` (whose offline switch :func:`_load_hub` reads), or the
    refusal that names the extra it comes with (``datasets`` requires ``huggingface_hub``)."""
    try:
        import datasets
        import datasets.config
    except ImportError:
        from actuator import engine

        raise DataRefusal(
            f"{data}: reading a Hugging Face Hub dataset needs the datasets library, which the "
            f"training engine installs: install the training engine for {engine.for_words()} "
            f"from the app, or run {engine.command()}.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    return datasets


def _hub_access(data: str, name: str) -> Exception | None:
    """huggingface_hub's access check of the dataset ``name`` (:func:`load_hub`'s first step):
    the Hub's own refusal (an HTTP error below 500: gated, missing or private) is raised as the
    data step's plain refusal; the error that kept the Hub from being asked (offline, no
    network, a server error) is returned, for :func:`_fetch_refused` to name when the copy on
    this computer fails too; ``None`` when the Hub let it be read."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        HfApi().auth_check(name, repo_type="dataset")
    except HfHubHTTPError as exc:
        if exc.response.status_code < 500:  # the Hub's answer: gated, missing or private
            raise _fetch_refused(data, exc, f"the dataset {name}") from None
        return exc
    except Exception as exc:  # noqa: BLE001 - not asked (offline, no network): the copy decides
        return exc
    return None


def _fetch_refused(
    data: str,
    exc: Exception,
    subject: str,
    unasked: Exception | None = None,
    *,
    named: str = (
        "owner/name, then /config and /split where the dataset has several, as its page's "
        "viewer shows them, for example openai/gsm8k/main/train, then @revision"
    ),
) -> DataRefusal:
    """A failed Hub dataset fetch as the data step's plain refusal: ``plain_error``'s sentence
    where it names the failure, naming ``subject`` where the library cannot name the dataset;
    else, when the Hub could not be asked, its sentence for that error (``unasked``: offline,
    the network), since ``datasets``' summary error has lost the class; else the library's own
    message with the next actions, ``named`` saying how the name is written. A named failure
    carries the code, facts and remedies of the mapping that wrote its sentence
    (``errors.refusal_record``), with the data string among the facts."""
    sentence, source = plain_error(exc, subject=subject), exc
    if sentence is None and unasked is not None:
        sentence, source = plain_error(unasked, subject=subject), unasked
    if sentence is not None:
        record = refusal_record(source)
        return DataRefusal(
            f"{data}: {sentence}",
            code=record["code"],
            facts={**record["facts"], "data": data},
            remedies=record["remedies"],
        )
    reason = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__  # its own period
    return DataRefusal(
        f"{data}: the Hugging Face Hub dataset could not be read: {reason}. Check the name "
        f"({named}), the network and the free disk, then run again"
    )


def hub_rows(
    spec: str, *, columns: Mapping[str, str] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """A Hub dataset's rows (:func:`load_hub`), and the digest the data step records of them
    (:func:`_rows_of`); ``columns``, the mapping they will be read through, says which columns
    hold the images read (:func:`_image_sources`)."""
    return _rows_of(load_hub(spec), _image_sources(columns), spec)


def _rows_of(
    dataset: datasets.Dataset, keys: Collection[str], spec: str
) -> tuple[str, list[dict[str, Any]]]:
    """``(the digest, the rows)`` of the Hub dataset ``spec`` as ``datasets`` loaded it, read a
    few rows at a time (:func:`_table_rows`): the digest over each row as JSON Lines
    (:func:`_line`), the rows with their Arrow nulls dropped (:func:`_unfilled`) and each image
    their columns ``keys`` hold as bytes checked and kept as its digest (:func:`_in_table`)."""
    digest, rows = hashlib.sha256(), []
    for number, row in enumerate(_table_rows(dataset), start=1):
        digest.update(_line(row))
        rows.append(_in_table(_unfilled(row), keys, spec, number))
    return "sha256:" + digest.hexdigest(), rows


def _line(row: Mapping[str, Any]) -> bytes:
    """A row read from a table, as the line of JSON Lines the data step's digest of such rows is
    made over: keys sorted, a value JSON cannot hold (a date, bytes) as its text."""
    return (json.dumps(row, sort_keys=True, default=str) + "\n").encode()


def _unfilled(row: dict[str, Any]) -> dict[str, Any]:
    """``row`` without the nulls Arrow writes for a nested key a record lacks: a Parquet file or a
    Hub dataset stores each column as one struct, so every tool's parameters and every call's
    arguments carry every other one's keys as null, which a chat template renders. TRL's
    documented remedy for such a dataset drops every null entry of a nested dict, recursively,
    and keeps each row's own columns, a null one too (``remove_none_values`` applied with
    ``Dataset.with_transform``, which hands it each column's values: 1.14.2
    ``trainer/utils.py:1230-1266``, ``MIGRATION.md:18-36``). Restated, not imported: this tier
    has no TRL (as :func:`_extract_prompt`), and importing it would load torch."""

    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: drop(item) for key, item in value.items() if item is not None}
        if isinstance(value, list):
            return [drop(item) for item in value]
        return value

    return {column: drop(value) for column, value in row.items()}


def hub_validated(
    spec: str,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
) -> Validated:
    """:func:`validate` for a source that is not a file on this computer: a Hub dataset's rows,
    read through the mapping and mapped, with :attr:`Validated.revision_verified` false where
    :func:`_load_hub` says so; or a container task set's tasks, ``harbor:<task set>`` (a Hub
    dataset id or a folder, :func:`_task_set`)."""
    from actuator.recipes.schema import HARBOR

    if spec.startswith(HARBOR):
        return _task_set(spec, kind, columns)
    dataset, verified = _load_hub(spec)
    keys = _image_sources(columns)
    digest, raw = _rows_of(dataset, keys, spec)
    rows = _validated(Path(spec), digest, raw, kind, columns, prefer)
    return replace(
        rows,
        revision_verified=verified,
        tables=((dataset, keys),) if rows.images else (),  # its images it may hold as bytes
    )


def _task_set(spec: str, kind: str | None, columns: Mapping[str, str] | None) -> Validated:
    """A container task set's tasks as rows of the shape ``tasks``: ``{"task_index", "task"}``
    each, the task's place in the set and its folder's name, exactly as Actuator's native
    :class:`~actuator.adapters.trl.harbor_native.HarborSpec` lists them (the folders holding a
    ``task.toml``, sorted, ``task_index`` their position), so that an index in the split names
    the same task to the trainer, which builds its spec over the same folder with those indices.

    ``spec`` is ``harbor:`` and a folder on this computer (one that exists, or a path by the
    product's one rule, ``flows.looks_like_local_dataset_path``), used where it is, or a Hub
    dataset id, optionally ``@<revision>``, whose task tree is fetched here at that revision or
    at the current one's commit (:func:`_fetch_tasks`), since ``HarborSpec`` fetches a Hub id
    with no revision. Either way ``HarborSpec`` is handed a folder, which must hold tasks as it
    reads them (a ``tasks`` folder, or task folders), else it would look the folder's path up on
    the Hub. :attr:`Validated.path` is the source resolved, ``harbor:<Hub id>@<commit>`` or
    ``harbor:<absolute folder>``, which :func:`write_split` records; :attr:`Validated.tasks` is
    that folder and :attr:`Validated.content` the SHA-256 over each listed task's files, by their
    names under the folder of tasks and their bytes, in the list's order. Listing reads folders:
    no container starts and neither Docker, ``harbor``, nor ``torch`` is needed."""
    from actuator.adapters.trl.harbor_native import HarborSpec
    from actuator.recipes.pipeline import looks_like_local_dataset_path
    from actuator.recipes.schema import HARBOR, hub_source

    task_set = spec[len(HARBOR) :]
    if columns:
        raise DataRefusal(
            f"{spec}: a task set's rows are its tasks, so it has no columns to name; leave out "
            f"--columns"
        )
    if kind is not None and kind not in SHAPES["tasks"]:
        raise DataRefusal(
            f"{spec}: its rows are tasks, which {list(SHAPES['tasks'])} train on, not {kind!r}"
        )
    local = Path(task_set).expanduser()
    if local.exists() or looks_like_local_dataset_path(task_set):
        folder, verified = local.resolve(), True
        if not folder.is_dir():
            raise DataRefusal(
                f"{spec}: there is no folder at {folder}; a task set on this computer is a "
                f"folder of tasks, each a folder with a task.toml"
            )
        source = f"{HARBOR}{folder}"
    else:
        name, revision = hub_source(task_set)
        if len(name.split("/")) != 2 or not all(name.split("/")):
            raise DataRefusal(
                f"{spec}: a task set is a Hugging Face Hub dataset named owner/name, optionally "
                f"followed by @revision, or a folder on this computer (an absolute path, or one "
                f"starting with ./)"
            )
        folder, verified = _fetch_tasks(spec, name, revision)
        source = f"{HARBOR}{name}@{folder.name}"  # the snapshot's folder is named by its commit
    if not ((folder / "tasks").is_dir() or any(folder.glob("*/task.toml"))):
        raise DataRefusal(
            f"{spec}: {folder} holds no tasks: a task is a folder with a task.toml, beside the "
            f"others or in a folder named tasks"
        )
    try:
        listed = HarborSpec(str(folder)).train_dataset.to_list()
    except ValueError as exc:  # its own sentence: no folder with a task.toml under the tasks
        raise DataRefusal(f"{spec}: {exc}") from None
    rows = [
        {"task_index": task["task_index"], "task": Path(task["task_dir"]).name} for task in listed
    ]
    return Validated(
        Path(source),
        "sha256:" + hashlib.sha256(b"".join(map(_line, rows))).hexdigest(),
        "tasks",
        rows,
        revision_verified=verified,
        tasks=str(folder),
        content=_tasks_content(listed),
    )


def _fetch_tasks(spec: str, name: str, revision: str | None) -> tuple[Path, bool]:
    """``(the folder, whether the pinned revision is the one read)`` of a Hub task set at
    ``revision``, fetched by the one loader every harness route shares
    (:func:`actuator.harness.task_sets.fetch_hub_task_set`: the whole snapshot of one commit, as
    real files rather than links into the cache, so a set whose task folders sit at its top and
    not in ``tasks/`` is found too), under the rules :func:`_load_hub` applies to a Hub dataset:
    the Hub's access check first, whose refusal is the refusal; when the Hub cannot be asked, the
    copy already on this computer. The folder is named by the snapshot's commit (huggingface_hub
    1.32.0 ``_snapshot_download.py:326``, ``:340``, ``:420``, ``:550``), so the commit read is
    always known: the pin is unverified only where it names anything but that full commit (a
    branch, a tag) and the Hub could not be asked or its offline switch is on, since the copy's
    record of that name may be older than the Hub's (``:317-322``)."""
    try:
        from huggingface_hub import HfApi, constants
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        from actuator import engine

        raise DataRefusal(
            f"{spec}: fetching a task set from the Hugging Face Hub needs huggingface_hub, which "
            f"the training engine installs: install the training engine for "
            f"{engine.for_words()} from the app, or run {engine.command()}.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    from actuator.harness.task_sets import fetch_hub_task_set

    subject, named = f"the task set {name}", "owner/name, then @revision"
    unasked: Exception | None = None
    try:
        HfApi().auth_check(name, repo_type="dataset")
    except HfHubHTTPError as exc:
        if exc.response.status_code < 500:  # the Hub's answer: gated, missing or private
            raise _fetch_refused(spec, exc, subject, named=named) from None
        unasked = exc
    except Exception as exc:  # noqa: BLE001 - not asked (offline, no network): the copy decides
        unasked = exc
    try:
        folder = fetch_hub_task_set(name, revision)
    except ActuatorRefusal as exc:  # a link out of the cache: the loader's own sentence
        raise DataRefusal(f"{spec}: {exc}") from None
    except Exception as exc:  # noqa: BLE001 - the fetch's every failure, by the one rule
        raise _fetch_refused(spec, exc, subject, unasked, named=named) from None
    cached = unasked is not None or constants.HF_HUB_OFFLINE
    return folder, revision is None or revision == folder.name or not cached


def preview(
    source: str | Path,
    *,
    columns: Mapping[str, str] | None = None,
    n: int = 5,
    method: str | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """What training would read from ``source`` (a local file or a Hub dataset), before
    anything trains: ``shape``, ``methods``, ``columns`` (always the source's own column names),
    ``rows`` (the count), ``sample`` (the first ``n`` rows as the mapping and the shape read
    them), ``read`` (each field of the form, by the column read as it: what the data step
    actually read, :attr:`Validated.read`, which a page pre-fills its mapping from),
    ``unused_columns`` (the columns not trained on, as ``split.json`` records them) and
    ``images`` (how many rows carry images, :attr:`Validated.images`; 0 for a set without), read
    by ``method``'s fields when one is named, as a train job with a goal reads them: a goal word
    (:data:`GOAL_KINDS`; ``auto`` names none) or a ``transform.kind``. A column
    set no format reads is not refused here, since that is when a mapping is needed: ``shape`` is
    ``None``, ``methods`` empty, ``sample`` the rows as they are (as JSON holds them), ``read``
    empty, every column unused, and ``images`` the rows holding something in an image column.
    Every other refusal is :func:`validate`'s. No sampled row carries its images (each leaves
    out the ``image`` and ``images`` columns), so the preview holds no image data.

    ``tokenizer``: a loaded tokenizer (the caller loads it, so this tier imports nothing new);
    each sampled row then also carries ``tokens``, each ``{"text", "trained"}``, the tokens
    the trainer reads and whether the loss trains on each, for ``method``
    (``actuator.adapters.trl.preview.masked_tokens``), and a preference row ``rejected_tokens``
    for its rejected answer."""
    from actuator.recipes.pipeline import local_dataset_path

    keys = _image_sources(columns)
    local = local_dataset_path(str(source))
    if local is None:
        path, (digest, raw) = Path(str(source)), hub_rows(str(source), columns=columns)
    else:
        path, (digest, raw) = local, _read(local, keys)
    found = list(dict.fromkeys(key for row in raw if isinstance(row, dict) for key in row))
    count = max(n, 0)
    try:
        prefer = None if method in (None, "auto") else GOAL_KINDS.get(method, method)
        base = None if local is None else local.parent
        rows = _validated(path, digest, raw, None, columns, prefer, base=base)
    except DataRefusal as exc:
        if not exc.columns:
            raise
        return {
            "shape": None,
            "methods": [],
            "columns": found,
            "rows": len(raw),
            "sample": [_imageless(_plain(row), keys) for row in raw[:count]],
            "read": {},
            "unused_columns": found,
            "images": sum(
                isinstance(row, dict) and any(row.get(key) not in (None, "", []) for key in keys)
                for row in raw
            ),
        }
    sample = rows.rows[:count]
    if tokenizer is not None:  # the trainer's layout, beside the trainer (as generate.py's)
        from actuator.adapters.trl.preview import masked_tokens

        sample = [masked_tokens(row, rows.shape, tokenizer, prefer) for row in sample]
    return {
        "shape": rows.shape,
        "methods": list(rows.methods),
        "columns": found,
        "rows": len(rows.rows),
        "sample": [_imageless(row, keys) for row in sample],
        "read": dict(rows.read),
        "unused_columns": list(rows.unused_columns),
        "images": rows.images,
        **({"auto_mapped": dict(rows.auto_mapped)} if rows.auto_mapped else {}),
    }


def _imageless(row: Any, keys: Collection[str]) -> Any:
    """``row`` without its columns of images, ``image``, ``images`` and the columns read as them,
    ``keys`` (:func:`_image_sources`): what :func:`preview` shows of a row (a raw value that is
    not a record, as it is)."""
    if not isinstance(row, Mapping):
        return row
    return {
        key: value for key, value in row.items() if key not in keys and key not in _IMAGE_COLUMNS
    }


def split_parts(dataset: str | Path) -> dict[str, Path] | None:
    """The ``train``, ``dev`` and ``unseen`` files beside a training split the data step wrote
    (:func:`write_split`), read from its ``split.json``; ``dev`` is absent when the split held no
    development rows (``actuator train`` holds them out only for ``training.select_best``).
    ``None`` when ``dataset`` is not such a split's ``train.jsonl`` (a Hub id, or a file the data
    step did not split)."""
    path = Path(str(dataset)).expanduser()
    if path.name != "train.jsonl" or _split_record(path) is None:
        return None
    parts = {name: path.parent / f"{name}.jsonl" for name in ("train", "dev", "unseen")}
    if not parts["dev"].is_file():
        del parts["dev"]
    return parts if parts["train"].is_file() and parts["unseen"].is_file() else None


def _read(path: Path, keys: Collection[str]) -> tuple[str, list[Any]]:
    """``(the SHA-256 of the file's bytes, its rows)``, read as the module docstring says;
    ``keys``, the columns of images a Parquet file's images are read from (:func:`_parquet`)."""
    suffix = path.suffix.lower()
    if suffix == ".partial":
        raise DataRefusal(
            f"{path}: a generation that did not finish; only a completed one is renamed "
            f"to .jsonl, and a partial one is never a dataset"
        )
    if suffix not in SUFFIXES:
        raise DataRefusal(f"{path}: reads {', '.join(SUFFIXES)} files, not {suffix!r}")
    if suffix == ".parquet":
        return _parquet(path, keys)
    try:
        data = path.read_bytes()
        text = data.decode("utf-8-sig")  # Excel's "CSV UTF-8" starts with a byte-order mark
    except (OSError, UnicodeDecodeError) as exc:
        raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if suffix in (".txt", ".md"):  # Q:/A: blocks become prompt-completion; else text lines
        qa_rows = parse_qa_text(text)
        if qa_rows:
            return digest, qa_rows
        return digest, [{"text": line} for line in text.splitlines() if line.strip()]
    if suffix == ".csv":
        return digest, list(csv.DictReader(io.StringIO(text)))
    if suffix == ".json" and text.lstrip().startswith("["):  # one JSON array of records
        try:
            rows = json.loads(text)
        except ValueError as exc:
            raise DataRefusal(f"{path}: is not a JSON array of records: {exc}") from None
        return digest, rows
    from actuator.data.jsonl import iter_jsonl_lines

    lines = list(iter_jsonl_lines(text))
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise DataRefusal(f"{path}: row {number} is not JSON: {exc}") from None
    return digest, rows


def _parquet(path: Path, keys: Collection[str]) -> tuple[str, list[Any]]:
    """``(the SHA-256 of the file's bytes, its rows)``: read a few rows at a time
    (:func:`_table_rows`), their Arrow nulls dropped (:func:`_unfilled`) and each image their
    columns ``keys`` hold as bytes checked and kept as its digest (:func:`_in_table`), so an image
    set is never all in memory. A file that cannot be read, or is not Parquet, is refused as
    such."""
    try:
        import pyarrow.parquet  # noqa: F401 - refused here by name; read in _table_rows
    except ImportError:
        raise DataRefusal(
            f"{path}: Parquet needs pyarrow, which comes with the trl extra: "
            f"{install_command('trl')}"
        ) from None
    try:
        digest = "sha256:" + _file_sha256(path)
    except OSError as exc:
        raise DataRefusal(f"{path}: cannot be read as a Parquet file: {exc}") from None
    rows = _table_rows(path)
    return digest, [
        _in_table(_unfilled(row), keys, path, number) for number, row in enumerate(rows, start=1)
    ]


def _map(
    row: dict[str, Any],
    path: Path,
    number: int,
    prefer: str | None,
    origin: Mapping[str, str],
    source: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any], set[str]]:
    """``(shape, the row in TRL's form, the keys of row its form reads)`` by the precedence of
    :data:`_FORMATS`; ``origin`` names each key's source column for a refusal, and ``source`` is
    the source row when the keys are the ones a mapping named (``None`` without a mapping), for
    the same refusal. Every other column rides along, except a key the trainers read as a field
    (:data:`_TRL_KEYS`) that is not its form's own: one form per row, whatever a mapping
    names."""
    keys = set(row)
    found = [
        entry
        for entry in _FORMATS
        if entry[2] <= keys
        and (
            entry[1] != "router-traces"
            or prefer == "router"
            or _looks_like_router_trace_row(row)
        )
    ]
    trains = [entry for entry in found if prefer in SHAPES[entry[1]]] if prefer else []
    chosen = trains[0] if trains else None
    if not found:
        raise _unknown(row, origin, path, number, source)
    name, shape, needed, also = chosen or found[0]
    read = set(needed | (also & keys))
    if name == "decision":
        exp = row["expected_output"]
        if not isinstance(exp, Mapping) or not exp:
            raise DataRefusal(
                f"{path}: row {number}'s expected_output must be a non-empty object mapping "
                "question names to labels"
            )
        out: dict[str, Any] = {"state": row["state"], "expected_output": dict(exp)}
        for extra_k in ("questions", "session_id", "metadata"):
            if extra_k in row and row[extra_k] is not None:
                out[extra_k] = row[extra_k]
    elif name in ("router-traces", "router-traces-prompt"):
        scores = row["scores"]
        if not isinstance(scores, Mapping):
            raise DataRefusal(
                f"{path}: row {number}'s scores must be an object mapping rubric or model names to numeric scores"
            )
        if name == "router-traces":
            turns = row["messages"]
            if not _role_turns(turns):
                raise DataRefusal(
                    f"{path}: row {number}'s messages is not a list of turns with a role and content"
                )
            out = {"messages": turns, "scores": dict(scores)}
        else:
            out = {"prompt": _prompt(row), "scores": dict(scores)}
        for extra_k in ("metadata", "metrics", "costs", "group_id", "session_id", "routing"):
            if extra_k in row and row[extra_k] is not None:
                out[extra_k] = row[extra_k]
    elif name == "preference":
        if "prompt" in read and _conversational(row["prompt"]) != _conversational(row["chosen"]):
            read -= {"prompt", "input"}  # TRL's maybe_extract_prompt: the prompt is implicit
        out = (
            {"prompt": _prompt(row), "chosen": row["chosen"], "rejected": row["rejected"]}
            if "prompt" in read
            else _extract_prompt(row["chosen"], row["rejected"])
        )
    elif name == "unpaired preference":
        label = row["label"]
        if isinstance(label, str) and label.lower() in ("true", "false"):
            label = label.lower() == "true"  # a CSV cell is text
        if not isinstance(label, bool):
            raise DataRefusal(f"{path}: row {number}'s label is {row['label']!r}, not true/false")
        out = {"prompt": _prompt(row), "completion": row["completion"], "label": label}
    elif name == "chat messages":
        turns = row["messages"]
        if not _role_turns(turns):
            column = origin["messages"]
            sharegpt = isinstance(turns, list) and bool(turns) and all(
                isinstance(turn, dict) and {"from", "value"} <= set(turn) for turn in turns
            )
            raise DataRefusal(
                f"{path}: row {number}'s {column} is not a list of turns with a role and content "
                f"(TRL's chat form)."
                + (
                    f" Its turns of from and value are ShareGPT's: read that column as ShareGPT "
                    f"with --columns {column}=conversations"
                    if sharegpt
                    else ""
                )
            )
        out = {"messages": turns, **({"tools": row["tools"]} if "tools" in row else {})}
    elif name == "sharegpt":
        out = _sharegpt(row, path, number)
    elif name == "dolly":
        out = {"messages": [
            {"role": "user", "content": _joined(row["instruction"], row["context"])},
            {"role": "assistant", "content": row["response"]},
        ]}
    elif name == "alpaca":
        turns = [{"role": "system", "content": row["system"]}] if row.get("system") else []
        for pair in row.get("history") or ():
            if not (isinstance(pair, list | tuple) and len(pair) == 2):
                raise DataRefusal(
                    f"{path}: row {number}'s history holds {pair!r}; each earlier turn is a "
                    f"[question, answer] pair"
                )
            turns.append({"role": "user", "content": pair[0]})
            turns.append({"role": "assistant", "content": pair[1]})
        turns += [
            {"role": "user", "content": _joined(row["instruction"], row.get("input"))},
            {"role": "assistant", "content": row["output"]},
        ]
        out = {"messages": turns}
    elif name == "prompt-completion":
        out = {"prompt": _prompt(row), "completion": row["completion"]}
    elif name == "prompt-only":
        out = {"prompt": _prompt(row)}
    elif name in ("retrieval-pairs", "anchor-positive"):
        q_val = row["query"] if "query" in row else row["anchor"]
        out = {"query": str(q_val), "positive": str(row["positive"])}
        if "negative" in row and row["negative"] is not None:
            out["negative"] = str(row["negative"])
        if "negatives" in row and row["negatives"] is not None:
            out["negatives"] = list(row["negatives"]) if isinstance(row["negatives"], (list, tuple)) else [str(row["negatives"])]
    elif name in ("scored-query-doc", "scored-query-doc-score", "scored-sentences", "scored-sentences-label"):
        q_val = row["query"] if "query" in row else row["sentence1"]
        d_val = row["document"] if "document" in row else row["sentence2"]
        raw_lbl = row["label"] if "label" in row and row["label"] is not None else row["score"]
        try:
            lbl = float(raw_lbl)
        except (TypeError, ValueError):
            raise DataRefusal(
                f"{path}: row {number}'s label/score is {raw_lbl!r}, expected a finite number"
            ) from None
        if not math.isfinite(lbl):
            raise DataRefusal(f"{path}: row {number}'s label/score must be finite, got {raw_lbl!r}")
        out = {"query": str(q_val), "document": str(d_val), "label": lbl}
    else:
        out = {"text": row["text"]}
    if needed & {"prompt", "chosen"} and not ("prompt" in read and isinstance(row["prompt"], str)):
        read.discard("input")  # TRL's shapes join `input` only after a text prompt they read
    if "tools" in read and "tools" not in out:
        out["tools"] = row["tools"]
    if "chat_template_kwargs" in row:
        read.add("chat_template_kwargs")
        parsed_ctk = _parse_chat_template_kwargs(row["chat_template_kwargs"], path, number)
        if parsed_ctk:
            out["chat_template_kwargs"] = parsed_ctk
    rides = {
        key: value
        for key, value in row.items()
        if key not in read and key not in out and key not in _TRL_KEYS
    }
    return shape, {**out, **rides}, read


RESERVED_CHAT_TEMPLATE_KWARGS: frozenset[str] = frozenset(
    {
        "tokenize",
        "add_generation_prompt",
        "tools",
        "return_tensors",
        "return_dict",
        "chat_template",
        "continue_final_message",
        "return_assistant_tokens_mask",
    }
)
"""Template keyword arguments owned by Actuator/TRL that dataset rows may never override."""

PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS: frozenset[str] = frozenset(
    {"sft", "dpo", "kto", "orpo", "simpo", "reward", "distill"}
)
"""TRL training methods whose row collators/formatters consume per-row ``chat_template_kwargs``."""


def supports_per_row_chat_template_kwargs(
    kind: str,
    *,
    engine: str | None = None,
    distill_on_policy: bool = False,
) -> bool:
    """Whether training consumes per-row ``chat_template_kwargs`` for ``(kind, engine)``.

    Returns ``False`` for the MLX engine (all methods), GRPO, on-policy distillation, SDFT,
    SDPO, MOPD, circuit breakers, ES, and specialist heads — which either ignore per-row
    ``chat_template_kwargs`` or take only a single uniform config-level ``chat_template_kwargs``.
    """
    if str(engine or "").strip().lower() == "mlx":
        return False
    norm = str(kind or "").strip().lower().replace("-", "_")
    if norm == "distill" and distill_on_policy:
        return False
    return norm in PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS


def clean_chat_template_kwargs(raw: Any) -> dict[str, Any]:
    """Normalize a row's ``chat_template_kwargs`` into a plain dict with ``None`` values and
    reserved Actuator/TRL keys stripped.

    Accepts a mapping, a JSON-object string (as CSV/Parquet or ``datasets``
    ``on_mixed_types="use_json"`` emits), or ``None``/empty string.
    """
    if raw is None or raw == "":
        return {}
    parsed: Any = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
    if isinstance(parsed, Mapping):
        return {
            str(k): v
            for k, v in parsed.items()
            if v is not None and str(k) not in RESERVED_CHAT_TEMPLATE_KWARGS
        }
    return {}


def _parse_chat_template_kwargs(raw: Any, path: Path, number: int) -> dict[str, Any] | None:
    """Validate and normalize a row's ``chat_template_kwargs`` during data ingestion."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise DataRefusal(
                f"{path}: row {number}'s chat_template_kwargs is not valid JSON: {exc}",
                code="invalid_chat_template_kwargs",
            ) from None
        if not isinstance(parsed, Mapping):
            raise DataRefusal(
                f"{path}: row {number}'s chat_template_kwargs must be a JSON object, "
                f"got {type(parsed).__name__}",
                code="invalid_chat_template_kwargs",
            )
    elif isinstance(raw, Mapping):
        parsed = raw
    else:
        raise DataRefusal(
            f"{path}: row {number}'s chat_template_kwargs must be an object/mapping, "
            f"got {type(raw).__name__}",
            code="invalid_chat_template_kwargs",
        )
    reserved = sorted({str(k) for k in parsed} & RESERVED_CHAT_TEMPLATE_KWARGS)
    if reserved:
        raise DataRefusal(
            f"{path}: row {number}'s chat_template_kwargs sets reserved template argument(s) "
            f"{', '.join(repr(k) for k in reserved)}, which Actuator/TRL owns "
            f"(reserved: {', '.join(sorted(RESERVED_CHAT_TEMPLATE_KWARGS))})",
            code="invalid_chat_template_kwargs",
        )
    cleaned = {str(k): v for k, v in parsed.items() if v is not None}
    return cleaned or None


def validate_chat_template_kwargs_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: Path | str = "<dataset>",
) -> bool:
    """Validate per-row ``chat_template_kwargs`` across an entire dataset.

    Returns ``True`` iff the dataset carries per-row ``chat_template_kwargs``.
    Raises :class:`DataRefusal` (``code="invalid_chat_template_kwargs"``) if:
    - Any row specifies a reserved keyword in :data:`RESERVED_CHAT_TEMPLATE_KWARGS`, OR
    - Some rows specify ``chat_template_kwargs`` and other rows omit it or declare a different
      set of keys (preventing PyArrow Struct null-padding from injecting ``None`` onto other rows).
    """
    src_path = Path(str(source))
    present: list[tuple[int, frozenset[str]]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping) or "chat_template_kwargs" not in row:
            continue
        raw_val = row.get("chat_template_kwargs")
        if raw_val in (None, "", {}):
            continue
        parsed = _parse_chat_template_kwargs(raw_val, src_path, idx)
        if parsed:
            present.append((idx, frozenset(parsed.keys())))
    if not present:
        return False
    first_idx, expected_keys = present[0]
    if len(present) < len(rows):
        present_indices = {idx for idx, _ in present}
        missing_idx = next(idx for idx in range(1, len(rows) + 1) if idx not in present_indices)
        raise DataRefusal(
            f"{source}: row {first_idx} sets chat_template_kwargs keys {sorted(expected_keys)}, "
            f"but row {missing_idx} omits chat_template_kwargs — every row in a dataset using "
            f"chat_template_kwargs must declare the exact same set of keys so PyArrow struct "
            f"null-padding cannot inject None values into chat templates",
            code="invalid_chat_template_kwargs",
        )
    for idx, row_keys in present[1:]:
        if row_keys != expected_keys:
            missing_keys = sorted(expected_keys - row_keys)
            extra_keys = sorted(row_keys - expected_keys)
            details: list[str] = []
            if missing_keys:
                details.append(f"missing {missing_keys}")
            if extra_keys:
                details.append(f"extra {extra_keys}")
            raise DataRefusal(
                f"{source}: row {idx}'s chat_template_kwargs keys {sorted(row_keys)} do not match "
                f"row {first_idx}'s keys {sorted(expected_keys)} ({', '.join(details)}) — every "
                f"row must declare the exact same set of chat_template_kwargs keys so PyArrow "
                f"struct null-padding cannot inject None values into chat templates",
                code="invalid_chat_template_kwargs",
            )
    return True


def _looks_like_router_trace_row(row: Mapping[str, Any]) -> bool:
    """Distinguish explicit router rows from ordinary SFT traces carrying feedback scores.

    Without ``prefer == "router"``, a row is classified as ``router-traces`` only when it
    carries explicit router structure: explicit ``costs``/``group_id``/``routing`` keys, or a
    multi-model score matrix (``len(numeric_scores) >= 2`` without a single row-level ``model``).
    """
    scores = row.get("scores")
    if not isinstance(scores, Mapping) or not scores:
        return False
    numeric_scores = [
        v
        for v in scores.values()
        if isinstance(v, (int, float, bool)) and (isinstance(v, bool) or math.isfinite(float(v)))
    ]
    if not numeric_scores:
        return False
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    raw_gid = row.get("group_id") if row.get("group_id") is not None else meta.get("group_id")
    has_group_id = raw_gid is not None and (not isinstance(raw_gid, str) or bool(raw_gid.strip()))
    has_costs = isinstance(row.get("costs"), Mapping) and bool(row.get("costs"))
    raw_routing = row.get("routing") if row.get("routing") is not None else meta.get("routing")
    has_routing = raw_routing is not None and (
        not isinstance(raw_routing, (str, Mapping, Sequence)) or bool(raw_routing)
    )
    if has_group_id or has_costs or has_routing:
        return True
    row_model = meta.get("model") or row.get("model")
    has_single_model = isinstance(row_model, str) and bool(row_model.strip())
    return not has_single_model and len(numeric_scores) >= 2


def _role_turns(turns: Any) -> bool:
    """Whether ``turns`` are TRL's chat turns: a non-empty list of dicts each with a ``role``."""
    return (
        isinstance(turns, list)
        and bool(turns)
        and all(isinstance(turn, dict) and "role" in turn for turn in turns)
    )


def _prompt(row: dict[str, Any]) -> Any:
    """The row's prompt, its ``input`` after it when both are text (the alpaca rule's join)."""
    prompt = row["prompt"]
    return _joined(prompt, row.get("input")) if isinstance(prompt, str) else prompt


def _conversational(value: Any) -> bool:
    """TRL's test of a conversational field: a list whose first item is a dict with a ``role``
    (``trl.data_utils.is_conversational``, ``data_utils.py:184-198``)."""
    return bool(value) and isinstance(value, list) and isinstance(value[0], dict) and (
        "role" in value[0]
    )


def _extract_prompt(chosen: Any, rejected: Any) -> dict[str, Any]:
    """The implicit prompt of a preference row, by TRL's rule (TRL 1.14.2 ``extract_prompt``,
    ``data_utils.py:657-667``), in Actuator's own code because this tier has no TRL: the longest
    shared prefix of the two answers (turns, or text up to the space before the first
    difference) is the prompt, and each answer keeps the rest. Its result is TRL's for every
    input with two non-empty answers, the two edge cases included: answers that agree over the
    shorter one's whole length are cut before their last shared element, and answers that differ
    at their first element, with ``chosen`` ending in a space, are both cut one element before
    their end. Where an answer is empty, TRL raises (its loop never binds the index it cuts at)
    and this returns an empty prompt with both answers whole."""
    shared = min(len(chosen), len(rejected))
    first = next((at for at in range(shared) if chosen[at] != rejected[at]), None)
    if first is None:
        cut = max(shared - 1, 0)  # TRL's rule ends on the last shared element, not after it
    elif chosen[first - 1] == " ":
        cut = first - 1  # the space stays with the answers; at first == 0 it is chosen[-1]
    else:
        cut = first
    return {"prompt": chosen[:cut], "chosen": chosen[cut:], "rejected": rejected[cut:]}


def _unknown(
    row: dict[str, Any],
    origin: Mapping[str, str],
    path: Path,
    number: int,
    source: Mapping[str, Any] | None,
) -> DataRefusal:
    """The refusal for a row no format reads: by its columns; under a mapping, when the row lacks
    named columns, by those (that row's own refusal, with no ``columns`` marker, so
    :func:`preview` raises it rather than asking for a mapping), else by
    what the mapping named (the source's other columns are not read, so they are not the
    reason)."""
    names = (
        f"your column names on the left, and on the right one of {', '.join(TARGETS)}, or the "
        f"column's own name; the mapping reads exactly the columns it names"
    )
    found = sorted(origin[key] for key in row)
    if source is not None:
        lacking = sorted(
            column
            for column in origin.values()
            if not any(name in source for name in _parts(column, list(source)))
        )
        if lacking:
            return DataRefusal(
                f"{path}: row {number} has no column {', '.join(lacking)} (its columns: "
                f"{', '.join(sorted(source))})"
            )
        named = ", ".join(
            f"{origin[key]} as {key}" if origin[key] != key else key for key in sorted(row)
        )
        return DataRefusal(
            f"{path}: row {number}: --columns reads only {named}, and those make no format "
            f"Actuator reads (each needs its own fields, for example prompt and completion, or "
            f"messages). Name every column to read, for example --columns "
            f"YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion ({names})",
            columns=found,
        )
    return DataRefusal(
        f"{path}: row {number} has the columns {', '.join(found)}, and Actuator cannot tell "
        f"which holds what. Name them with --columns, for example --columns "
        f"YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion ({names})",
        columns=found,
    )


def _sharegpt(row: dict[str, Any], path: Path, number: int) -> dict[str, Any]:
    """A ShareGPT row as TRL's ``messages`` (and ``tools``), read as the module docstring says;
    a ``conversations`` column already holding TRL's ``role``/``content`` turns is read as it is."""
    conversations = row["conversations"]
    if _role_turns(conversations):
        turns = list(conversations)
    else:
        turns = [_sharegpt_turn(turn, path, number) for turn in conversations]
    if row.get("system") and not (turns and turns[0]["role"] == "system"):
        turns.insert(0, {"role": "system", "content": row["system"]})  # a leading turn wins
    out: dict[str, Any] = {"messages": turns}
    tools = row.get("tools")
    if tools:
        tools = _json(tools, path, number, "tools") if isinstance(tools, str) else tools
        if not (isinstance(tools, list) and all(isinstance(tool, dict) for tool in tools)):
            raise DataRefusal(f"{path}: row {number}'s tools is not a list of tool descriptions")
        out["tools"] = [
            tool if tool.get("type") == "function" and "function" in tool
            else {"type": "function", "function": tool}
            for tool in tools
        ]
    return out


def _sharegpt_turn(turn: Any, path: Path, number: int) -> dict[str, Any]:
    """One ShareGPT ``from``/``value`` turn as TRL's: the role values a chat template knows, a
    ``function_call`` turn as an assistant turn's ``tool_calls``."""
    tag = turn.get("from") if isinstance(turn, dict) else None
    if tag == _TOOL_CALL:
        calls = _json(turn.get("value"), path, number, "a function_call turn")
        calls = calls if isinstance(calls, list) else [calls]
        if not all(isinstance(call, dict) and "name" in call for call in calls):
            raise DataRefusal(
                f"{path}: row {number}'s function_call turn is not a call: write it as "
                f'{{"name": ..., "arguments": {{...}}}}, as LLaMA-Factory\'s sharegpt does'
            )
        calls = [{"type": "function", "function": call} for call in calls]
        return {"role": "assistant", "tool_calls": calls}
    role = _SHAREGPT_ROLES.get(tag)
    if role is None:
        raise DataRefusal(
            f"{path}: row {number} has a turn whose 'from' is not one of "
            f"{sorted([*_SHAREGPT_ROLES, _TOOL_CALL])}: {turn!r}"
        )
    return {"role": role, "content": turn.get("value")}


def _json(text: Any, path: Path, number: int, what: str) -> Any:
    """``text`` read as the JSON a ShareGPT file holds it as, refused by the row it is in."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError as exc:
        raise DataRefusal(f"{path}: row {number}'s {what} is not JSON: {exc}") from None


def _joined(prompt: Any, context: Any) -> Any:
    """The prompt, then its context after a blank line (the Alpaca template's order)."""
    return f"{prompt}\n\n{context}" if context else prompt


def with_system_prompt(rows: Validated, text: str) -> Validated:
    """``rows`` with ``text`` as the system turn of every row that has none (a row's own system
    turn is its data, and wins), so training, the gate and the export read one framing
    (``transform.system_prompt``). A text prompt and its answers become turns
    for it (:func:`conversational`); plain ``text`` rows have no turns to frame and are refused,
    as is a task set, whose instructions are its tasks' own."""
    if rows.shape == "text":
        raise DataRefusal(
            f"{rows.path}: holds plain text, which has no turns for a system prompt to frame; "
            f"give prompts with answers or conversations, or leave out the system prompt"
        )
    if rows.shape == "tasks":
        raise DataRefusal(
            f"{rows.path}: is a task set, whose instructions are its tasks' own, so there are no "
            f"turns here for a system prompt to frame; leave out the system prompt"
        )
    field = "messages" if rows.shape == "messages" else "prompt"
    system = {"role": "system", "content": text}
    out = []
    for row in rows.rows:
        row = conversational(row, rows.shape)
        turns = list(row[field])
        if not (turns and turns[0].get("role") == "system"):
            turns.insert(0, system)
        out.append({**row, field: turns})
    return replace(rows, rows=out)


def prompted(rows: Validated) -> Validated:
    """``rows`` as on-policy distillation reads them: each with a ``prompt`` for the student to
    answer, TRL's ``DistillationTrainer``'s one required column (1.14.2
    ``distillation_trainer.py:339-345``). A conversation becomes TRL's conversational
    prompt-completion form, the turns before its last assistant turn as the prompt and that turn
    as the completion, so the student answers what the conversation asked and the held-out check
    scores the conversation's own answer, as it scores a completion. Prompt-completion and
    prompt-only rows already have a prompt and are returned as they are; any other shape is
    refused (it has nothing to ask)."""
    if rows.shape in ("prompt-completion", "prompt-only"):
        return rows
    if rows.shape != "messages":
        raise DataRefusal(
            f"{rows.path}: holds {rows.shape} rows, and distillation on the student's own answers "
            f"needs a prompt in each example for the student to answer; give prompts (with or "
            f"without answers) or conversations"
        )
    out = []
    for number, row in enumerate(rows.rows, start=1):
        turns = list(row["messages"])
        last = next(
            (i for i in range(len(turns) - 1, -1, -1) if turns[i].get("role") == "assistant"), None
        )
        if not last:  # no assistant turn, or nothing asked before the first one
            raise DataRefusal(
                f"{rows.path}: example {number} has no assistant reply after a question, so "
                f"there is nothing for the student to answer; every conversation needs at least "
                f"one question and its reply"
            )
        kept = {key: value for key, value in row.items() if key != "messages"}
        out.append({**kept, "prompt": turns[:last], "completion": [turns[last]]})
    return replace(rows, shape="prompt-completion", rows=out)


def near_duplicates(
    rows: Sequence[Mapping[str, Any]], *, shape: str, threshold: float = 0.9
) -> list[int]:
    """The rows that are near copies of an earlier row, by datasketch's MinHash LSH over each
    row's words (the set of its words, as datasketch's own examples hash them): a row whose
    estimated Jaccard similarity to a row kept before it is at least ``threshold`` (0.9,
    ``MinHashLSH``'s own default, with its 128 permutations; datasketch 2.0.0 ``lsh.py:147-150``).
    Only what the row trains and is judged on is compared (:data:`_TRAINED`, as :func:`split`
    tells copies apart), never a riding column or a turn's role; and two rows are near copies
    only where their images are the same bytes, in the same order (none, for rows without).
    Exact copies are near copies."""
    if not 0 < threshold <= 1:
        raise DataRefusal(
            f"a near-duplicate similarity of {threshold:g} is not a share: give one above 0 and "
            f"at most 1 (0.9 leaves out rows sharing nearly all their words)"
        )
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        raise DataRefusal(
            "finding near-duplicate rows needs the datasketch library, which comes with the trl "
            f"extra: {install_command('trl')}"
        ) from None
    index = MinHashLSH(threshold=threshold, num_perm=128)
    kept: dict[int, MinHash] = {}
    pictures: dict[int, list[str]] = {}  # a kept row -> its images' SHA-256s
    dropped = []
    for number, row in enumerate(rows):
        trained = {k: v for k, v in row.items() if k in _TRAINED[shape]}
        words = set(_words(" ".join(_texts(trained))))
        sketch = MinHash(num_perm=128)
        for word in sorted(words):
            sketch.update(word.encode("utf-8"))
        images = [_image_sha(image) for image in row.get("images") or ()]
        # The index's answer is approximate; each candidate is checked by its estimate.
        if any(
            pictures[other] == images and sketch.jaccard(kept[other]) >= threshold
            for other in index.query(sketch)
        ):
            dropped.append(number)
            continue
        index.insert(number, sketch)
        kept[number] = sketch
        pictures[number] = images
    return dropped


def _texts(value: Any) -> list[str]:
    """Every string a row's fields hold, a turn's ``role`` and a part's ``type`` left out."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [t for k, v in value.items() if k not in ("role", "type") for t in _texts(v)]
    if isinstance(value, list):
        return [t for item in value for t in _texts(item)]
    return []


def mix(
    sources: Sequence[Validated],
    parts: Sequence[Mapping[str, list[int]]],
    *,
    weights: Sequence[float] | None,
    seed: int,
) -> tuple[Validated, dict[str, list[int]], dict[str, Any]]:
    """Several sources, each already split (:func:`split`), as one split: ``(the sources' rows
    as one Validated, its parts, the mix record split.json keeps as "mix")``.

    The training rows are mixed as ``datasets.interleave_datasets`` mixes datasets, called on
    each source's training row positions: with ``weights``, a source drawn by those
    probabilities for each row until one runs out (its default ``first_exhausted``), as
    LLaMA-Factory's ``interleave_probs`` does; without, the sources one after another
    (``concatenate_datasets``, LLaMA-Factory's default ``concat``). The development and unseen
    rows of every source are all kept, so the gate judges each source's own held-out rows. A
    source's training row that is a copy of another source's held-out row is left out first, so
    a held-out row is never also trained on (:func:`split`'s rule, across sources). Every source
    must hold rows of one shape, and a task set is never mixed: its rows name tasks of its one
    folder. Where a source has images, every mixed row holds ``images`` (:func:`_validated`'s
    rule), and the mix's :attr:`Validated.content` is the digest of its sources' own, in order."""
    shapes = {rows.shape for rows in sources}
    if len(shapes) > 1:
        held = "; ".join(f"{rows.path} holds {rows.shape}" for rows in sources)
        raise DataRefusal(
            f"Your datasets hold different kinds of rows ({held}), and one run trains one method "
            f"on one kind. Mix datasets of one kind"
        )
    shape = sources[0].shape
    if shape == "tasks":
        raise DataRefusal(
            f"{' and '.join(str(rows.path) for rows in sources)} are task sets, and a run trains "
            f"on one task set, whose rows name the tasks of its one folder; give one"
        )
    offsets = [sum(len(rows.rows) for rows in sources[:i]) for i in range(len(sources))]
    held_out: dict[str, int] = {}  # a held-out row's trained content -> its source
    for number, (source, cut) in enumerate(zip(sources, parts, strict=True)):
        for name in ("dev", "unseen"):
            for i in cut.get(name, ()):
                held_out.setdefault(_content(source.rows[i], shape), number)
    trains, left_out = [], []
    for number, (source, cut) in enumerate(zip(sources, parts, strict=True)):
        kept = [
            i
            for i in cut["train"]
            if held_out.get(_content(source.rows[i], shape), number) == number
        ]
        left_out.append(len(cut["train"]) - len(kept))
        if not kept:
            raise DataRefusal(
                f"{source.path}: none of its training rows is left once the copies of the other "
                f"datasets' held-out rows are left out; it adds nothing to train on"
            )
        trains.append([offsets[number] + i for i in kept])
    order = _interleaved(trains, weights, seed)
    digest = hashlib.sha256("".join(source.sha256 for source in sources).encode()).hexdigest()
    images = sum(source.images for source in sources)
    rows = []
    for source in sources:
        for number, row in enumerate(source.rows, start=1):
            if images and "images" not in row:  # a source without images, in a mix with them
                _placed(row, shape, 0, source.path, number)
                row = {**row, "images": []}
            rows.append(row)
    mixed = Validated(
        Path(" + ".join(str(source.path) for source in sources)),
        "sha256:" + digest,
        shape,
        rows,
        tuple(dict.fromkeys(c for source in sources for c in source.unused_columns)),
        revision_verified=all(source.revision_verified for source in sources),
        images=images,
        content=_sha256_json([source.content for source in sources]) if images else None,
        digests=tuple(
            row
            for source in sources
            for row in (source.digests or ((),) * len(source.rows))
        )
        if images
        else (),
        tables=tuple(table for source in sources for table in source.tables),
    )
    out = {
        "train": order,
        **{
            name: [offsets[n] + i for n, cut in enumerate(parts) for i in cut.get(name, ())]
            for name in ("dev", "unseen")
            if any(cut.get(name) for cut in parts)
        },
    }
    record = {
        "strategy": "interleave_under" if weights else "concat",
        "seed": seed,
        "sources": [
            {
                "path": str(source.path),
                "sha256": source.sha256,
                "rows": len(source.rows),
                **({"weight": weights[number]} if weights else {}),
                **{name: len(p.get(name, ())) for name in ("train", "dev", "unseen")},
                "left_out_as_held_out_elsewhere": left_out[number],
                "mixed": sum(
                    offsets[number] <= i < offsets[number] + len(source.rows) for i in order
                ),
            }
            for number, (source, p) in enumerate(zip(sources, parts, strict=True))
        ],
    }
    return mixed, out, record


def distinct_examples(rows: Sequence[Mapping[str, Any]], shape: str) -> int:
    """How many distinct examples ``rows`` of ``shape`` hold, told apart as :func:`split` tells
    them apart (:func:`_content`)."""
    return len({_content(row, shape) for row in rows})


def _content(row: Mapping[str, Any], shape: str) -> str:
    """What tells copies apart: the fields a row of ``shape`` trains and is judged on, and its
    images by their bytes, never their names (two rows with one text and other images are two
    rows; one image under two names is one). A row without images is told apart by those fields
    alone."""
    trained = {k: v for k, v in row.items() if k in _TRAINED[shape]}
    if row.get("images"):
        trained["images"] = [_image_sha(image) for image in row["images"]]
    return json.dumps(trained, sort_keys=True)


def _interleaved(
    trains: Sequence[list[int]], weights: Sequence[float] | None, seed: int
) -> list[int]:
    """The training rows' order: ``datasets.interleave_datasets(probabilities=..., seed=...)``
    over each source's row positions (datasets 4.8.5 ``arrow_dataset.py:7192-7230``), or the
    sources one after another without weights."""
    if not weights:
        return [i for train in trains for i in train]
    try:
        import datasets
    except ImportError:
        from actuator import engine

        raise DataRefusal(
            f"mixing datasets by weight needs the datasets library, which the training engine "
            f"installs: install the training engine for {engine.for_words()} from the app, or "
            f"run {engine.command()}.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    total = sum(weights)
    picked = datasets.interleave_datasets(
        [datasets.Dataset.from_dict({"i": train}) for train in trains],
        probabilities=[w / total for w in weights],
        seed=seed,
        stopping_strategy="first_exhausted",
    )
    return list(picked["i"])


def _normalize_group_key(val: Any) -> str:
    """Normalize a non-missing group value for grouping and counting."""
    return val.strip() if isinstance(val, str) else str(val)


def _is_missing_group(val: Any) -> bool:
    """Return True when a group-by value is None, blank/whitespace string, or NaN."""
    if val is None:
        return True
    if isinstance(val, str):
        return not val.strip()
    if isinstance(val, float):
        return math.isnan(val)
    return False


def split(
    rows: list[dict[str, Any]],
    *,
    shape: str,
    seed: int,
    dev: float,
    unseen: float,
    group_by: str | None = None,
) -> dict[str, list[int]]:
    """Row indices for train, dev and unseen, by ``seed``: the search's rule
    (``random.Random(seed).shuffle``, sorted index lists), over distinct rows, so the
    copies of a duplicated example land on one side and a held-out row is never also
    trained on. When ``group_by`` is set, union-find over ``(group_by, exact_content)``
    keeps all rows sharing the same group value (such as a patient, study, repo, scaffold,
    or document ID) and any exact content duplicates strictly in one split with zero
    cross-split group leakage.

    The unseen part holds each distinct example once, its first copy: the held-out check judges
    every unseen row as one example, so a copy judged again would count one example twice in
    the comparison and in its significance test. The other copies are in no part (set aside:
    neither trained on nor judged); :func:`write_split` records how many."""
    contents: list[str] = []
    if group_by is not None:
        all_cols = list(dict.fromkeys(k for row in rows for k in row))
        if group_by not in all_cols:
            raise DataRefusal(
                f"--group-by {group_by!r}: column not found in dataset "
                f"(available columns: {', '.join(all_cols)})"
            )
        missing = [
            idx + 1
            for idx, row in enumerate(rows)
            if _is_missing_group(row.get(group_by))
        ]
        if missing:
            raise DataRefusal(
                f"--group-by {group_by!r}: row {missing[0]} has an empty, missing, or NaN group "
                f"value ({len(missing)} row(s) missing); fill every row's {group_by!r} before "
                f"splitting"
            )
        # Union-find over group_by values AND exact content so neither groups nor exact copies
        # can leak across train/dev/unseen.
        parent = list(range(len(rows)))

        def _find_root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find_root(a), _find_root(b)
            if ra != rb:
                parent[rb] = ra

        first_by_group: dict[str, int] = {}
        first_by_content: dict[str, int] = {}
        for idx, row in enumerate(rows):
            gkey = _normalize_group_key(row[group_by])
            ckey = _content(row, shape)
            contents.append(ckey)
            if gkey in first_by_group:
                _union(first_by_group[gkey], idx)
            else:
                first_by_group[gkey] = idx
            if ckey in first_by_content:
                _union(first_by_content[ckey], idx)
            else:
                first_by_content[ckey] = idx

        grouped: dict[int, list[int]] = {}
        for idx in range(len(rows)):
            grouped.setdefault(_find_root(idx), []).append(idx)
        order = list(grouped.values())
    else:
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            groups.setdefault(_content(row, shape), []).append(index)
        order = list(groups.values())
    random.Random(seed).shuffle(order)

    def fits(n: int) -> bool:
        n_dev, n_unseen = round(n * dev), round(n * unseen)
        return (n_dev >= 1 or dev == 0) and n_unseen >= 1 and n_dev + n_unseen < n

    if not fits(len(order)):
        need = next(n for n in range(len(order) + 1, 100_000) if fits(n))
        held = "training and unseen-test parts" if dev == 0 else (
            "training, development and unseen-test parts"
        )
        if group_by is not None:
            raise DataRefusal(
                f"You gave {len(order)} distinct {group_by!r} groups; at least {need} groups are "
                f"needed so that the {held} each get one (--dev {dev}, --unseen {unseen}). "
                f"Add more groups or adjust --dev/--unseen."
            )
        if shape == "tasks":
            raise DataRefusal(
                f"The task set has {len(order)} tasks; at least {need} are needed, so that the "
                f"{held} each get one (--dev {dev}, --unseen {unseen}). Use a task set with more "
                f"tasks, or hold back a larger share with --unseen."
            )
        raise DataRefusal(
            f"You gave {len(order)} distinct examples; at least {need} are needed, so that the "
            f"{held} each get one (--dev {dev}, --unseen {unseen}). Add more examples."
        )
    n_dev, n_unseen = round(len(order) * dev), round(len(order) * unseen)
    if group_by is not None:
        # Inside unseen groups, keep every distinct example while still deduplicating exact copies
        unseen_groups: list[list[int]] = []
        seen_unseen_content: set[str] = set()
        for group in order[n_dev : n_dev + n_unseen]:
            kept_group: list[int] = []
            for idx in group:
                ckey = contents[idx]
                if ckey not in seen_unseen_content:
                    seen_unseen_content.add(ckey)
                    kept_group.append(idx)
            unseen_groups.append(kept_group)
    else:
        unseen_groups = [group[:1] for group in order[n_dev : n_dev + n_unseen]]
    parts = {
        "train": order[n_dev + n_unseen :],
        **({"dev": order[:n_dev]} if n_dev else {}),
        # one copy of each distinct example: each is judged once
        "unseen": unseen_groups,
    }
    return {name: sorted(i for group in groups_ for i in group) for name, groups_ in parts.items()}


def write_split(
    rows: Validated,
    parts: Mapping[str, list[int]],
    out: str | Path,
    *,
    source: str,
    seed: int,
    fractions: Mapping[str, float],
    evals: Sequence[str] = (),
    columns: Mapping[str, str] | None = None,
    mix: Mapping[str, Any] | None = None,
    near_duplicates: Mapping[str, Any] | None = None,
    system_prompt: str | None = None,
    group_by: str | None = None,
) -> dict[str, Any]:
    """Write ``parts`` (:func:`split`) as ``train.jsonl``, ``dev.jsonl`` (when it has rows) and
    ``unseen.jsonl`` under ``out``, check the training rows against each of ``evals``
    (:func:`decontaminate`, Tulu 3's criterion), and write the record, ``split.json``, which
    :func:`split_parts` reads. Returns the record; its ``contamination`` names any overlap, and
    it holds ``"revision_verified": false`` only where :attr:`Validated.revision_verified` is
    false (the receipt's data block carries it). ``mix`` (:func:`mix`'s record),
    ``near_duplicates`` (what :func:`near_duplicates` left out) and ``system_prompt`` (the text
    :func:`with_system_prompt` wrote into the rows) are recorded when given, and
    ``copies_set_aside``, the rows in no part, where there are any: copies of a held-back example
    (:func:`split` keeps one copy of each in the unseen part; :func:`mix` leaves out a source's
    training copy of another source's held-back row), neither trained on nor judged. Rows that name files
    add what they name: ``images`` (:attr:`Validated.images`) where rows carry images, ``tasks``
    (:attr:`Validated.tasks`) for a task set, and ``content`` (:attr:`Validated.content`) for
    either; a task set's ``source.path`` is its resolved form (:func:`_task_set`), whatever
    ``source`` the caller passed.

    The split holds its images: each image a written row carries is written into ``out``'s
    ``images`` folder, once, named by its SHA-256, and the row names that file, so the split is
    whole by itself and nothing it holds is read again to check it. An image file is copied
    (:func:`_held`); an image a table holds as bytes is read from that table again and written
    straight there (:func:`_from_tables`), so the split's is the one copy Actuator makes. Each
    file is written to a name beside it and renamed into place, so a split written again over the
    same folder reuses the files already there."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folder = (out / "images").resolve()
    _from_tables(rows, parts, folder)
    (out / "dev.jsonl").unlink(missing_ok=True)  # a split written again with no dev part
    for name, indices in parts.items():
        lines = "".join(json.dumps(_held(rows, i, folder)) + "\n" for i in indices)
        (out / f"{name}.jsonl").write_text(lines, encoding="utf-8")
    set_aside = len(rows.rows) - len({i for indices in parts.values() for i in indices})
    record = {
        "schema": SPLIT_SCHEMA,
        "source": {
            "path": str(rows.path) if rows.shape == "tasks" else source,
            "sha256": rows.sha256,
        },
        # only when false: the pinned revision was not verified (Validated.revision_verified)
        **({} if rows.revision_verified else {"revision_verified": False}),
        **({"columns": dict(columns)} if columns else {}),
        "shape": rows.shape,
        "methods": list(rows.methods),
        "seed": seed,
        "fractions": dict(fractions),
        "rows": len(rows.rows),
        "unused_columns": list(rows.unused_columns),
        # only for rows that name files: how many carry images, the task set's folder, and the
        # digest of the bytes they name (the kept measurement of the original model is keyed on it)
        **({"images": rows.images} if rows.images else {}),
        **({"tasks": rows.tasks} if rows.tasks else {}),
        **({"content": rows.content} if rows.content else {}),
        **({"mix": dict(mix)} if mix else {}),
        **({"near_duplicates": dict(near_duplicates)} if near_duplicates else {}),
        **({"system_prompt": system_prompt} if system_prompt else {}),
        **(
            {
                "group_by": group_by,
                "group_counts": {
                    name: len({_normalize_group_key(rows.rows[i][group_by]) for i in indices})
                    for name, indices in parts.items()
                },
            }
            if group_by
            else {}
        ),
        **({"copies_set_aside": set_aside} if set_aside > 0 else {}),
        **parts,
        "contamination": (
            decontaminate(
                out / "train.jsonl",
                list(evals),
                shape=rows.shape,
                rows=[rows.rows[i] for i in parts["train"]],
            )
            if evals
            else {}
        ),
    }
    (out / "split.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _held(rows: Validated, index: int, folder: Path) -> dict[str, Any]:
    """Row ``index`` of ``rows`` as the split holds it: each of its images in ``folder`` once,
    named by its SHA-256 (:attr:`Validated.digests`, from the read that checked it) and the
    suffix of its own name (:func:`_suffix`), and named by that file's absolute path, the form
    TRL's readers of the split open (a path, as ``datasets.Image`` decodes one); a row without
    images as it is. An image file is copied, never linked, so a change to the file an image came
    from never reaches the split; an image its table holds is there already
    (:func:`_from_tables`)."""
    row = rows.rows[index]
    if not row.get("images"):
        return row
    named = []
    for image, sha in zip(row["images"], rows.digests[index], strict=True):
        if isinstance(image, Mapping):  # held in its table, written by _from_tables
            file = folder / f"{sha}{image['suffix']}"
        else:
            file = folder / f"{sha}{_suffix(image)}"
            _written(file, lambda staged, source=image: shutil.copyfile(source, staged))
        named.append(str(file))
    return {**row, "images": named}


def _from_tables(rows: Validated, parts: Mapping[str, list[int]], folder: Path) -> None:
    """Write into ``folder`` each image the rows ``parts`` names hold in their table
    (:func:`_in_table`) and ``folder`` lacks, named by its SHA-256 and suffix: each table the
    rows came from (:attr:`Validated.tables`) is read again, a few rows at a time
    (:func:`_table_rows`), and an image is written the first time its bytes' digest is one
    wanted. An image no table holds any more as it was read (the table changed since) is refused,
    before any part of the split is written."""
    wanted: dict[str, set[Path]] = {}
    for indices in parts.values():
        for index in indices:
            for image in rows.rows[index].get("images") or ():
                if isinstance(image, Mapping):
                    file = folder / f"{image['sha256']}{image['suffix']}"
                    if not file.is_file():
                        wanted.setdefault(image["sha256"], set()).add(file)
    for table, keys in rows.tables:
        for row in _table_rows(table) if wanted else ():
            for key in keys:
                value = row.get(key)
                for entry in value if isinstance(value, list) else [value]:
                    data = entry.get("bytes") if isinstance(entry, Mapping) else None
                    if not isinstance(data, bytes | bytearray):
                        continue
                    for file in wanted.pop(hashlib.sha256(data).hexdigest(), ()):
                        _written(file, lambda staged, data=data: staged.write_bytes(data))
            if not wanted:
                break
    if wanted:
        raise DataRefusal(
            f"{rows.path}: {len(wanted)} of the images its rows hold are no longer in it as they "
            f"were read (it changed while the split was being written), so the split was not "
            f"written; run it again"
        )


def decontaminate(
    train: str | Path, specs: list[str], *, shape: str, rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The contamination check (:func:`contamination`'s criterion) of a split's training rows,
    ``rows`` of ``shape`` as the data step wrote them to ``train`` (read from memory, so their
    form is never told again), against each evaluation's test items, keyed by the evaluation: a
    pack's prompts, or an ``lm-eval:<task>``'s text it declares for decontamination, else its
    prompt (``actuator.eval.spec.prompts_for``). ``heldout``
    has none to check: its unseen rows are split from the same data and never trained on."""
    from actuator.eval.spec import HELDOUT, prompts_for

    dataset = str(Path(train).resolve())
    return {
        spec: _covered(dataset, shape, rows, prompts_for(spec)) for spec in specs if spec != HELDOUT
    }


CONTAMINATION_NGRAM = 8
CONTAMINATION_THRESHOLD = 0.5
"""Tulu 3's criterion: a test item is in the training data when more than
half of its words are covered by 8-grams it shares with one training document. The Tulu 3 report
(arXiv 2411.15124v5, section 3.2 "Prompt Decontamination"): "we consider the test instance itself to
have significant overlap with a train instance if more than 50% of the test tokens have 8-gram
matches with the same training instance". open-instruct's own tool computes that score
(``decontamination/search.py:68-140``, ``ngram_match``) and compares it strictly, ``score >
match_threshold`` (``:310-318``), with no default threshold of its own (``:216-220``; main
``3bb2656``, the same at tag v0.3.0)."""


def contamination(dataset: str, prompts: Sequence[str]) -> dict[str, Any]:
    """Whether one run's training rows hold an evaluation's test items, by Tulu 3's criterion
    (:data:`CONTAMINATION_THRESHOLD`): the one check ``train``, ``actuator data split`` and the
    search run (``actuator.search.selection.contamination`` is this function).

    ``dataset`` is a ``transform.dataset`` value, resolved by the product's one path rule
    (``actuator.recipes.pipeline.local_dataset_path``); a local file is read as the data step reads
    it (:func:`validate`) and recorded by its resolved path; a Hub id is recorded
    ``not_checked``. A file that cannot be read is ``not_checked`` with the reason: the record
    reports on the data, never on a run."""
    from actuator.recipes.pipeline import local_dataset_path

    record: dict[str, Any] = {"dataset": dataset}
    try:
        path = local_dataset_path(dataset)
        if path is None:
            reason = f"transform.dataset {dataset!r} is a Hub dataset id, so its rows were not read"
            return _not_checked(dataset, reason)
        record["dataset"] = str(path.resolve())
        read = validate(path)
    except (OSError, ValueError, ActuatorRefusal) as exc:
        reason = f"{record['dataset']} could not be read: {type(exc).__name__}: {exc}"
        return _not_checked(record["dataset"], reason)
    return _covered(record["dataset"], read.shape, read.rows, prompts)


def _not_checked(dataset: str, reason: str) -> dict[str, Any]:
    return {
        "method": _METHOD,
        "dataset": dataset,
        "training_rows_checked": 0,
        "overlapping_items": 0,
        "status": "not_checked",
        "reason": reason,
    }


_METHOD = f"{CONTAMINATION_NGRAM}gram-coverage>{CONTAMINATION_THRESHOLD:g}"


def _covered(
    dataset: str, shape: str, rows: Sequence[Mapping[str, Any]], prompts: Sequence[str]
) -> dict[str, Any]:
    r"""open-instruct's n-gram score (``decontamination/search.py:68-140``) of each test item:
    the share of its words that lie in an 8-gram it shares with one training document, the best
    such document. A document is one prompt text of a row (:func:`_prompt_side`). An item is in
    the training data when its score exceeds :data:`CONTAMINATION_THRESHOLD`; ``matches`` names
    each such item with its best row and score, ``overlapping_rows`` every row with a document
    above it, ``max_score`` the largest score of any item. Words are lowercased ``\w+`` runs,
    where open-instruct takes spaCy's tokens (spaCy is not a dependency); an
    item of fewer than eight words cannot be covered. A task set's rows hold no prompt (its
    instructions are in its tasks' folders, which are not read here), so it is ``not_checked``,
    never ``clean``."""
    if shape == "tasks":
        reason = f"{dataset} holds a task set's tasks, whose instructions this check does not read"
        return _not_checked(dataset, reason)
    n = CONTAMINATION_NGRAM
    words = [_words(prompt) for prompt in prompts]
    where: dict[tuple[str, ...], list[tuple[int, int]]] = {}  # 8-gram -> (item, first word)
    for item, tokens in enumerate(words):
        for first in range(len(tokens) - n + 1):
            where.setdefault(tuple(tokens[first : first + n]), []).append((item, first))
    best: dict[int, tuple[float, int]] = {}  # item -> (its best score, that row)
    above: list[int] = []
    for number, row in enumerate(rows):
        over = False
        for document in _prompt_side(row, shape):
            tokens = _words(document)
            grams = {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
            covered: dict[int, set[int]] = {}
            for gram in grams & where.keys():
                for item, first in where[gram]:
                    covered.setdefault(item, set()).update(range(first, first + n))
            for item, positions in covered.items():
                score = len(positions) / len(words[item])
                if score > best.get(item, (0.0, 0))[0]:
                    best[item] = (score, number)
                over = over or score > CONTAMINATION_THRESHOLD
        if over:
            above.append(number)
    matches = [
        {"item": item, "row": row, "score": round(score, 4), "prompt": prompts[item][:120]}
        for item, (score, row) in sorted(best.items())
        if score > CONTAMINATION_THRESHOLD
    ]
    return {
        "method": _METHOD,
        "dataset": dataset,
        "training_rows_checked": len(rows),
        "overlapping_items": len(matches),
        "status": "overlap" if matches else "clean",
        "reason": None,
        "overlapping_rows": above,  # positions among the training rows
        "max_score": round(max((score for score, _ in best.values()), default=0.0), 4),
        "matches": matches,
    }


def _prompt_side(row: Mapping[str, Any], shape: str) -> list[str]:
    """One training row's prompt texts, each its own document: open-instruct
    indexes only one role's turns, each turn alone (``decontamination/README.md``, "Indexing"),
    and the Tulu 3 report computes "overlap in the prompts alone". A ``messages`` row's user
    turns; a prompt-shaped row's ``prompt``, or its user turns when it is in turns; a ``text``
    row's text, which holds its prompt and answer together with no side to separate. Its
    completions and the columns riding beside it are not read."""
    if shape == "text":
        return [row["text"]] if isinstance(row.get("text"), str) else []
    if shape in ("retrieval-pairs", "scored-pairs"):
        for key in ("query", "anchor", "sentence1", "question"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return [val]
        return []
    prompt = row.get("messages") if shape == "messages" else row.get("prompt")
    if isinstance(prompt, str):
        return [prompt]
    turns = prompt if isinstance(prompt, list) else []
    texts = []
    for turn in turns:
        if not (isinstance(turn, dict) and turn.get("role") == "user"):
            continue
        content = turn.get("content")
        if isinstance(content, list):  # parts: the text of each
            content = " ".join(
                part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        if isinstance(content, str):
            texts.append(content)
    return texts


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class _VerifiedKitTokenizerRuntime:
    """Runs a verified source-only tokenizer serving-kit's ``<slug>.c`` + ``<slug>.atok`` directly.

    Enforces the exact same fail-closed 10-prompt startup parity check and 1-in-256 continuous
    shadow verification against ``stock_tokenizer`` as :class:`FastTokenizerAdapter`, while
    loading the kit's verified ``.atok`` table and compiling from the kit's verified ``.c`` source.
    """

    def __init__(
        self,
        kit_dir: Path,
        stock_tokenizer: Any,
        *,
        num_threads: int | None = None,
        shadow_check_interval: int = 256,
    ) -> None:
        import ctypes
        import hashlib
        import os
        import struct

        from actuator.compress.vocab_adapt import compute_tokenizer_fingerprint
        from actuator.kernels.cpu_c11 import _compare_exact_batch_ids, _reference_encode_batch
        from actuator.kernels.fast_tokenizer import (
            STARTUP_PARITY_PROMPTS,
            compile_first_party_atok_library,
        )
        from actuator.kernels.tokenizer_spec import (
            ATOK_HEADER_SIZE,
            FLAG_REQUIRES_PCRE2,
            export_atok,
        )

        self._stock = stock_tokenizer
        self._compare_fn = _compare_exact_batch_ids
        self._ref_encode_fn = _reference_encode_batch
        self._shadow_interval = max(1, int(shadow_check_interval))
        self._batch_counter = 0
        self._shadow_checks_run = 0
        self._ctx: Any = None
        self._lib: Any = None

        tok_dir = kit_dir / "tokenizers"
        c_files = sorted(tok_dir.glob("*.c")) if tok_dir.is_dir() else []
        if not c_files:
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: missing tokenizers/<slug>.c.",
                code="incompatible",
                facts={"kit_dir": str(kit_dir)},
            )
        c_path = c_files[0]
        slug = c_path.stem
        atok_path = tok_dir / f"{slug}.atok"
        if not atok_path.is_file():
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: missing tokenizers/{slug}.atok.",
                code="incompatible",
                facts={"kit_dir": str(kit_dir), "slug": slug},
            )
        atok_bytes = atok_path.read_bytes()
        if len(atok_bytes) < ATOK_HEADER_SIZE:
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: truncated .atok table ({len(atok_bytes)} bytes).",
                code="incompatible",
                facts={"kit_dir": str(kit_dir), "slug": slug},
            )

        # Verify kit matches the live model tokenizer (by tokenizer_fingerprint if recorded in
        # receipt.json, and by .atok SHA-256 fallback for kits without stored fingerprints).
        rec_path = kit_dir / "receipt.json"
        rec_doc = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
        model_fps = {compute_tokenizer_fingerprint(stock_tokenizer)}
        backend = getattr(stock_tokenizer, "backend_tokenizer", None)
        if backend is not None:
            model_fps.add(compute_tokenizer_fingerprint(backend))

        kit_fps: set[str] = set()
        for key in ("tokenizer_fingerprint", "backend_tokenizer_fingerprint"):
            val = rec_doc.get(key)
            if isinstance(val, str) and val.strip():
                kit_fps.add(val.strip())
        for ver in rec_doc.get("verification_receipts") or ():
            if not isinstance(ver, Mapping):
                continue
            rm = ver.get("raw_metadata")
            if isinstance(rm, Mapping):
                for key in ("tokenizer_fingerprint", "backend_tokenizer_fingerprint"):
                    val = rm.get(key)
                    if isinstance(val, str) and val.strip():
                        kit_fps.add(val.strip())

        kit_table_sha = hashlib.sha256(atok_bytes).hexdigest()
        if kit_fps and not (kit_fps & model_fps):
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: kit tokenizer_fingerprint does not "
                "match the model's tokenizer.",
                code="incompatible",
                facts={
                    "kit_dir": str(kit_dir),
                    "kit_fingerprints": sorted(kit_fps),
                    "model_fingerprints": sorted(model_fps),
                },
            )
        # Always verify full .atok bytes (includes normalizer, pre-tokenizer, merges, post-processor)
        # because vocab fingerprints alone omit normalizer/pre-tokenizer changes.
        expected_bytes, _ = export_atok(stock_tokenizer)
        expected_sha = hashlib.sha256(expected_bytes).hexdigest()
        if kit_table_sha != expected_sha:
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: kit .atok table SHA-256 "
                f"({kit_table_sha[:16]}...) does not match the model's tokenizer "
                f"({expected_sha[:16]}...).",
                code="incompatible",
                facts={
                    "kit_dir": str(kit_dir),
                    "kit_table_sha256": kit_table_sha,
                    "expected_table_sha256": expected_sha,
                },
            )

        header_flags = int(struct.unpack_from("<I", atok_bytes, 40)[0])
        requires_pcre2 = bool(header_flags & FLAG_REQUIRES_PCRE2)
        self.source_path = c_path
        self.atok_path = atok_path
        self.table_sha256 = kit_table_sha
        self.library_path = compile_first_party_atok_library(
            source_path=c_path,
            require_pcre2=requires_pcre2,
        )

        lib = ctypes.CDLL(str(self.library_path))
        lib.atok_init.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_int32]
        lib.atok_init.restype = ctypes.c_void_p
        lib.atok_free.argtypes = [ctypes.c_void_p]
        lib.atok_free.restype = None
        lib.atok_encode_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.atok_encode_batch.restype = ctypes.c_int64
        self._lib = lib

        threads = int(num_threads) if num_threads is not None else min(4, max(1, os.cpu_count() or 1))
        table_buf = (ctypes.c_uint8 * len(atok_bytes)).from_buffer_copy(atok_bytes)
        ctx_ptr = lib.atok_init(table_buf, len(atok_bytes), threads)
        if not ctx_ptr:
            raise ActuatorRefusal(
                f"atok_init failed while loading tokenizer serving-kit {kit_dir}.",
                code="runtime_failed",
            )
        self._ctx = ctypes.c_void_p(ctx_ptr)

        prompts = list(STARTUP_PARITY_PROMPTS)
        for add_sp in (False, True):
            cand = self._encode_raw(prompts, add_special_tokens=add_sp)
            self._verify_or_refuse(
                prompts, cand, add_special_tokens=add_sp, phase="kit_startup_10_prompt_check"
            )

    @property
    def shadow_checks_run(self) -> int:
        return self._shadow_checks_run

    def close(self) -> None:
        if self._ctx is not None and self._ctx.value and self._lib is not None:
            self._lib.atok_free(self._ctx)
            self._ctx = None

    def _encode_raw(self, texts: Sequence[str], *, add_special_tokens: bool) -> list[list[int]]:
        import array
        import ctypes

        if self._ctx is None or not self._ctx.value:
            raise ActuatorRefusal("Tokenizer kit runtime is already closed.", code="runtime_failed")
        num_docs = len(texts)
        if num_docs == 0:
            return []
        encoded = [t.encode("utf-8") for t in texts]
        doc_offsets = array.array("Q", [0])
        cursor = 0
        for b in encoded:
            cursor += len(b)
            doc_offsets.append(cursor)
        text_bytes = b"".join(encoded)
        if text_bytes:
            text_arr = (ctypes.c_uint8 * len(text_bytes)).from_buffer_copy(text_bytes)
            text_ptr = ctypes.cast(text_arr, ctypes.POINTER(ctypes.c_uint8))
        else:
            text_ptr = ctypes.POINTER(ctypes.c_uint8)()

        doc_off_arr = (ctypes.c_uint64 * len(doc_offsets)).from_buffer(doc_offsets)
        out_offsets = array.array("Q", [0] * (num_docs + 1))
        out_off_arr = (ctypes.c_uint64 * len(out_offsets)).from_buffer(out_offsets)
        out_cap = max(1024, len(text_bytes) + num_docs * 8 + 256)
        while True:
            out_ids = array.array("i", [0] * out_cap)
            out_ids_arr = (ctypes.c_int32 * out_cap).from_buffer(out_ids)
            rc = int(
                self._lib.atok_encode_batch(
                    self._ctx,
                    text_ptr,
                    doc_off_arr,
                    num_docs,
                    1 if add_special_tokens else 0,
                    out_ids_arr,
                    out_off_arr,
                    out_cap,
                )
            )
            if rc == -2:
                out_cap *= 2
                continue
            if rc < 0:
                raise ActuatorRefusal(
                    f"atok_encode_batch failed with error code {rc}.",
                    code="runtime_failed",
                    facts={"error_code": rc},
                )
            return [list(out_ids[int(out_offsets[d]) : int(out_offsets[d + 1])]) for d in range(num_docs)]

    def _verify_or_refuse(
        self,
        texts: Sequence[str],
        cand_ids: Sequence[Sequence[int]],
        *,
        add_special_tokens: bool,
        phase: str,
    ) -> None:
        ref_ids = self._ref_encode_fn(self._stock, texts, add_special_tokens=add_special_tokens)
        ok, msg = self._compare_fn(cand_ids, ref_ids, texts)
        if not ok:
            raise ActuatorRefusal(
                f"Fast tokenizer kit parity mismatch during {phase}: {msg}",
                code="fast_tokenizer_parity_mismatch",
                facts={"phase": phase, "table_sha256": self.table_sha256, "detail": msg},
            )

    def batch_encode(
        self,
        texts: Sequence[str],
        *,
        add_special_tokens: bool = True,
    ) -> list[list[int]]:
        text_list = list(texts)
        ids = self._encode_raw(text_list, add_special_tokens=add_special_tokens)
        self._batch_counter += 1
        if text_list and (self._batch_counter % self._shadow_interval == 0):
            self._shadow_checks_run += 1
            self._verify_or_refuse(
                text_list,
                ids,
                add_special_tokens=add_special_tokens,
                phase=f"kit_continuous_shadow_check_batch_{self._batch_counter}",
            )
        return ids


def pretokenize_text_dataset_fast(
    dataset: Any,
    tokenizer: Any,
    *,
    fast_tokenizer: str = "off",
    max_length: int | None = None,
    packing: bool = False,
    batch_size: int = 2048,
    num_threads: int | None = None,
    trainer_args: Mapping[str, Any] | None = None,
    eos_token: str | None = None,
    truncation_mode: str | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    """Opt-in Arrow ``input_ids`` pre-tokenization bypass for plain-text SFT datasets.

    When ``fast_tokenizer == "off"`` (the default), returns ``(dataset, None)``
    immediately with zero overhead. Skips cleanly when ``packing=True``,
    ``tokenizer.truncation_side == "left"``, ``trainer_args.eos_token`` is set,
    or ``trainer_args.truncation_mode == "keep_end"`` so packed document tails,
    custom EOS overrides, and ``keep_end`` semantics are never altered. When
    ``"auto"`` or a verified tokenizer serving-kit directory path is supplied on
    a plain-text dataset (``"text"`` column only, no ``"input_ids"``, no
    conversational/prompt-completion/image columns), batch-tokenizes via
    first-party C11/SIMD (loading the kit's verified ``<slug>.c`` +
    ``<slug>.atok`` directly when a kit path is given, with fail-closed startup
    + 1-in-256 shadow verification), appends ``eos_token_id`` when missing to
    match TRL ``SFTTrainer``, truncates strictly to ``max_length``, and
    materializes an Arrow-backed Hugging Face ``Dataset`` holding ``input_ids``
    so TRL skips ``datasets.map``.
    """
    mode = str(fast_tokenizer or "off").strip()
    if not mode or mode.lower() in ("off", "none", "false"):
        return dataset, None

    if packing:
        return dataset, None
    trunc_side = str(getattr(tokenizer, "truncation_side", "right") or "right").strip().lower()
    if trunc_side == "left":
        return dataset, None
    tr_map = trainer_args if isinstance(trainer_args, Mapping) else {}
    eff_eos_override = eos_token if eos_token is not None else tr_map.get("eos_token")
    if eff_eos_override is not None and str(eff_eos_override) != "":
        return dataset, None
    eff_trunc_mode = (
        truncation_mode if truncation_mode is not None else tr_map.get("truncation_mode")
    )
    if str(eff_trunc_mode or "").strip().lower() == "keep_end":
        return dataset, None

    cols = list(getattr(dataset, "column_names", ()) or ())
    if not cols or "text" not in cols or "input_ids" in cols:
        return dataset, None
    ineligible_cols = {"messages", "conversations", "prompt", "completion", "images", "image"}
    if any(c in ineligible_cols for c in cols):
        return dataset, None

    kit_dir: Path | None = None
    if mode.lower() != "auto":
        from actuator.kernels.serving_kit import verify_serving_kit

        raw_path = Path(mode).expanduser()
        kit_dir = (
            raw_path / "serving-kit"
            if (raw_path / "serving-kit" / "manifest.json").is_file()
            else raw_path
        )
        ok, problems = verify_serving_kit(kit_dir)
        if not ok:
            raise ActuatorRefusal(
                f"Refusing --fast-tokenizer kit {kit_dir}: failed serving-kit verification "
                f"({'; '.join(problems)}).",
                code="incompatible",
                facts={"fast_tokenizer": mode, "problems": problems},
            )

    texts = [str(t) for t in dataset["text"]]
    if not texts:
        return dataset, None

    raw_eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_id: int | None = (
        int(raw_eos_id)
        if isinstance(raw_eos_id, int) and not isinstance(raw_eos_id, bool)
        else None
    )

    max_len = int(max_length) if (max_length is not None and int(max_length) > 0) else None
    step = max(1, int(batch_size))
    all_ids: list[list[int]] = []
    total_tokens = 0
    adapter: Any
    if kit_dir is not None:
        adapter = _VerifiedKitTokenizerRuntime(kit_dir, tokenizer, num_threads=num_threads)
    else:
        from actuator.kernels.fast_tokenizer import FastTokenizerAdapter

        adapter = FastTokenizerAdapter(tokenizer, num_threads=num_threads)
    try:
        for start in range(0, len(texts), step):
            chunk = texts[start : start + step]
            encoded = adapter.batch_encode(chunk, add_special_tokens=True)
            for ids in encoded:
                row_ids = list(ids)
                if eos_id is not None and (not row_ids or row_ids[-1] != eos_id):
                    row_ids.append(eos_id)
                if max_len is not None and len(row_ids) > max_len:
                    row_ids = row_ids[:max_len]
                total_tokens += len(row_ids)
                all_ids.append(row_ids)
        shadow_checks = adapter.shadow_checks_run
    finally:
        adapter.close()

    import datasets as hf_datasets
    import pyarrow as pa

    arrow_table = pa.table({"input_ids": pa.array(all_ids, type=pa.list_(pa.int64()))})
    pretokenized = hf_datasets.Dataset(arrow_table)
    stats = {
        "fast_tokenizer": mode,
        "used_serving_kit": kit_dir is not None,
        "rows": len(all_ids),
        "tokens": total_tokens,
        "max_length": max_len,
        "shadow_checks_run": shadow_checks,
        "bypassed_trl_map": True,
    }
    return pretokenized, stats
