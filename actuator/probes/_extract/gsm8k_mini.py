#!/usr/bin/env python
"""Build the ``gsm8k-mini`` probe pack from GSM8K at a pinned revision.

Committed so the pack's provenance is reproducible rather than asserted. Run:

    .venv/bin/python -m actuator.probes._extract.gsm8k_mini

Nothing in the library imports this module; it is a build tool that writes
``actuator/probes/packs/gsm8k-mini/`` and then exits. It needs network access and
``pyarrow`` (already present via ``datasets``), neither of which the runtime does.

**Method, stated exactly because the pack's provenance quotes it.** The source is
the ``main`` configuration's ``test`` split of ``openai/gsm8k`` at the commit sha
pinned in :data:`REVISION`. Row indices are drawn with
``random.Random(SEED).sample(range(n_rows), N)`` and then **sorted**, so the pack
is a stable, reproducible subset rather than an order that depends on how the
sample happened to come out. GSM8K answers carry a ``#### <value>`` marker; the
value after the marker is the recorded answer and the reasoning above it is
discarded, because the rubric grades the final number only.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
"""Pinned commit sha of ``openai/gsm8k``, read from the Hub API.

A branch name would make "the pack came from GSM8K" true and unreproducible; a
sha makes it checkable.
"""

SPLIT_FILE = "main/test-00000-of-00001.parquet"
SEED = 0
N = 64
OUT = Path(__file__).resolve().parents[1] / "packs" / "gsm8k-mini"


def _api(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as response:
        return response.read()


def main() -> int:
    import pyarrow.parquet as pq

    meta = _api(f"https://huggingface.co/api/datasets/{REPO}")
    if meta.get("sha") != REVISION:
        print(
            f"NOTE: {REPO} HEAD is now {meta.get('sha')}, the pack is pinned to "
            f"{REVISION}. Downloading the pinned revision, not HEAD."
        )
    blob = _download(
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{SPLIT_FILE}"
    )
    table = pq.read_table(io.BytesIO(blob))
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()

    indices = sorted(random.Random(SEED).sample(range(len(questions)), N))
    rows = []
    for rank, index in enumerate(indices):
        raw = answers[index]
        if "####" not in raw:
            raise SystemExit(f"row {index} has no '####' marker; the format assumption is wrong")
        rows.append(
            {
                "id": f"gsm8k-mini-{rank:03d}",
                "text": questions[index].strip(),
                "answer": raw.split("####")[-1].strip().replace(",", ""),
                "check": "",
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    prompts = OUT / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    digest = "sha256:" + hashlib.sha256(prompts.read_bytes()).hexdigest()

    manifest = {
        "name": "gsm8k-mini",
        "version": "1.0.0",
        "seed": SEED,
        "mask_policy": "shifted_attention",
        "rubric": {"kind": "final_number_exact_match", "params": {}},
        "provenance": {
            "source": REPO,
            "revision": REVISION,
            "method": (
                f"{SPLIT_FILE} at the pinned revision; row indices drawn with "
                f"random.Random(seed={SEED}).sample(range({len(questions)}), {N}) and "
                f"sorted; answer taken as the text after the '####' marker with "
                f"thousands separators removed"
            ),
            "script": "actuator/probes/_extract/gsm8k_mini.py",
            "sha256": digest,
            "row_indices": indices,
        },
    }
    (OUT / "pack.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT / "PROVENANCE.md").write_text(
        "# gsm8k-mini\n\n"
        f"- source: `{REPO}`\n"
        f"- revision: `{REVISION}`\n"
        f"- file: `{SPLIT_FILE}`\n"
        f"- rows: {N} of {len(questions)}, indices recorded in `pack.json`\n"
        f"- selection: `random.Random({SEED}).sample(...)`, sorted\n"
        f"- answer field: text after the `####` marker\n"
        f"- prompts.jsonl: `{digest}`\n"
        f"- produced by: `actuator/probes/_extract/gsm8k_mini.py`\n"
        ,
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {N} prompts to {OUT}  ({digest})")
    return 0


if __name__ == "__main__":  # pragma: no cover - a build tool
    raise SystemExit(main())
