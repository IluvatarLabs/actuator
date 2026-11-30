"""Build the frozen SQuAD extraction data (``squad-json-mini``) in the probe-pack format.

Reuses the GSM8K builder's pinned-source / seeded-sample convention. No data
framework is needed because SQuAD already provides independently labeled spans.
Run with --source-dir pointing at downloaded train-v1.1.json/dev-v1.1.json.
The selected source hashes are fixed below; runtime pack loading stays offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

REVISION = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
SOURCE = "https://github.com/rajpurkar/SQuAD-explorer"
HASHES = {
    "train": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}
ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "actuator/probes/packs/squad-json-mini"
DATA = ROOT / "examples/data"
INSTRUCTION = (
    'Extract the answer to the question from the passage. Return only a JSON object '
    'with exactly one key, "answer", whose value is a string quoting the answer span. '
    'Do not include explanations, Markdown, or other keys.\n\n'
)


def rows(source_dir: Path, split: str) -> list[dict]:
    data = (source_dir / f"{split}-v1.1.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError(f"{split} data does not match the pinned SQuAD source")
    result = []
    for article in json.loads(data)["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answers = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                for answer in qa["answers"]:
                    start = answer["answer_start"]
                    if context[start:start + len(answer["text"])] != answer["text"]:
                        raise ValueError(f"invalid source answer span: {qa['id']}")
                result.append({
                    "index": len(result), "id": qa["id"], "title": article["title"],
                    "context": context, "question": qa["question"], "answers": answers,
                })
    return result


def select(source: list[dict], count: int) -> list[dict]:
    # Contexts are bounded in size so measuring locally stays practical.
    # Selection is independent of model output or reference score.
    eligible = [r for r in source if len(r["context"]) <= 1600 and r["answers"]]
    return sorted(random.Random(0).sample(eligible, count), key=lambda r: r["index"])


def prompt(row: dict) -> str:
    return INSTRUCTION + f"Passage:\n{row['context']}\n\nQuestion: {row['question']}"


def write_jsonl(path: Path, records: list[dict]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source_dir: Path) -> dict:
    train = select(rows(source_dir, "train"), 256)
    dev = select(rows(source_dir, "dev"), 64)
    for key in ("id", "context"):
        if {r[key] for r in train} & {r[key] for r in dev}:
            raise ValueError(f"training and held-out data overlap on {key}")
    PACK.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    digest = write_jsonl(PACK / "prompts.jsonl", [
        {"id": r["id"], "text": prompt(r), "answer": json.dumps(r["answers"]),
         "check": "json_object"} for r in dev
    ])
    train_digest = write_jsonl(DATA / "squad-json-train.jsonl", [
        {"prompt": [{"role": "user", "content": prompt(r)}],
         "completion": [{"role": "assistant", "content": json.dumps({"answer": r["answers"][0]})}]}
        for r in train
    ])
    method = (
        "SQuAD v1.1 dev; flatten article/paragraph/question order, retain contexts "
        "at most 1600 characters, random.Random(0).sample(eligible, 64), sorted by "
        "original row index. All annotated answer alternatives retained. "
        "Training: independently sample 256 rows from the official train split."
    )
    manifest = {
        "name": "squad-json-mini", "version": "1.0.0", "seed": 0,
        "mask_policy": "shifted_attention",
        "rubric": {"kind": "squad_json_exact_match", "params": {}},
        "provenance": {
            "source": SOURCE, "revision": REVISION, "method": method,
            "script": "actuator/probes/_extract/squad_json_mini.py",
            "sha256": "sha256:" + digest, "row_indices": [r["index"] for r in dev],
        },
    }
    (PACK / "pack.json").write_text(json.dumps(manifest, indent=2) + "\n")
    evidence = {
        "source": SOURCE, "revision": REVISION, "source_hashes": HASHES,
        "method": method, "train_count": len(train), "dev_count": len(dev),
        "train_ids": [r["id"] for r in train], "dev_ids": [r["id"] for r in dev],
        "train_row_indices": [r["index"] for r in train],
        "dev_row_indices": [r["index"] for r in dev],
        "train_sha256": train_digest, "dev_sha256": digest,
        "overlap_by_id": 0, "overlap_by_context": 0,
    }
    (DATA / "squad-json-provenance.json").write_text(json.dumps(evidence, indent=2) + "\n")
    (PACK / "PROVENANCE.md").write_text(
        "# squad-json-mini\n\n"
        f"Source: {SOURCE} at `{REVISION}`.\n\n{method}\n\n"
        "Source split: `dataset/dev-v1.1.json`; this is a small development subset, "
        "not an official SQuAD leaderboard evaluation or evidence of unseen pretraining data.\n\n"
        "Scoring reimplements the released SQuAD v1.1 exact-match convention: "
        "lowercase, remove ASCII punctuation and articles, collapse whitespace, "
        "accept any annotated alternative. The answer must also be returned as a "
        "single JSON string field. Wrong values in valid JSON fail.\n\n"
        "[Released reference evaluator](https://github.com/allenai/bi-att-flow/blob/"
        "master/squad/evaluate-v1.1.py). Reproduction script: "
        "`actuator/probes/_extract/squad_json_mini.py`.\n\n"
        f"Prompt SHA-256: `{digest}`. Training split/IDs and source hashes: "
        "`examples/data/squad-json-provenance.json`. The existing manifest records "
        "the source attribution metadata.\n"
    )
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_dir)
    print(json.dumps({k: result[k] for k in ("train_count", "dev_count", "train_sha256", "dev_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
