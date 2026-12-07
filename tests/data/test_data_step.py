"""The data step on a user's file: mapped, split and checked before any training."""

from __future__ import annotations

import argparse
import csv
import json

from actuator.data import cli
from actuator.probes import load_pack


def test_a_csv_is_mapped_split_without_leaks_and_its_evaluation_overlap_refused(tmp_path) -> None:
    """Consumer: the user bringing their own data (``actuator data split``; ``actuator train
    --data/--eval`` calls the same functions). Failures: a format mapped to the wrong
    field, a split that leaks (copies of one example on both sides), and training rows
    holding the evaluation's prompts going unreported before training."""
    planted = [probe.text for probe in load_pack("format-invariants").prompts[:3]]
    rows = [("Repeat this.", text, text) for text in planted]
    rows += [(f"Name thing {i}.", "", f"thing {i}") for i in range(6)]  # thing 0 has copies
    rows += [rows[3]] * 10 + [("Translate.", "bonjour", "hello")]
    source = tmp_path / "data.csv"
    with source.open("w", newline="") as stream:
        csv.writer(stream).writerows([("instruction", "input", "output"), *rows])
    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    out = tmp_path / "split"
    argv = ["split", str(source), "--out", str(out), "--eval", "format-invariants"]
    assert cli.run(parser.parse_args(argv)) == 2

    record = json.loads((out / "split.json").read_text())
    parts = {name: record[name] for name in ("train", "dev", "unseen")}
    side = {index: name for name, indices in parts.items() for index in indices}
    assert sorted(side) == list(range(len(rows))) and len(side) == sum(map(len, parts.values()))
    written = {
        index: json.loads(line)
        for name, indices in parts.items()
        for index, line in zip(indices, (out / f"{name}.jsonl").read_text().splitlines())
    }
    assert written[len(rows) - 1]["messages"] == [
        {"role": "user", "content": "Translate.\n\nbonjour"},
        {"role": "assistant", "content": "hello"},
    ]
    assert {side[i] for i, row in enumerate(rows) if row == rows[3]} == {side[3]}
    check = record["contamination"]["format-invariants"]
    trained = {parts["train"][i] for i in check["overlapping_rows"]}
    assert check["status"] == "overlap"
    assert trained == {0, 1, 2} & set(parts["train"])


def test_iter_rows_as_trained_streams_all_text_formats(tmp_path) -> None:
    """iter_rows_as_trained lazily yields the same rows as rows_as_trained across JSONL, JSON
    arrays, CSV, plain text, and written split parts."""
    from actuator.data.rows import iter_rows_as_trained, rows_as_trained

    sample = [{"prompt": f"Q{i}", "completion": f"A{i}"} for i in range(5)]

    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in sample), encoding="utf-8")
    assert list(iter_rows_as_trained(jsonl, "sft")) == rows_as_trained(jsonl, "sft")[0]

    json_arr = tmp_path / "rows.json"
    json_arr.write_text(json.dumps(sample), encoding="utf-8")
    assert list(iter_rows_as_trained(json_arr, "sft")) == rows_as_trained(json_arr, "sft")[0]

    csv_file = tmp_path / "rows.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        for r in sample:
            w.writerow([r["prompt"], r["completion"]])
    assert list(iter_rows_as_trained(csv_file, "sft")) == rows_as_trained(csv_file, "sft")[0]

    txt_file = tmp_path / "rows.txt"
    txt_file.write_text("first line\nsecond line\n", encoding="utf-8")
    assert list(iter_rows_as_trained(txt_file, "sft")) == rows_as_trained(txt_file, "sft")[0]


def test_iter_rows_as_trained_preserves_images_and_ignores_unrelated_split_json(tmp_path) -> None:
    """iter_rows_as_trained preserves non-empty image/images fields on unsplit local files and
    never treats an unrelated split.json beside train.jsonl as an Actuator split."""
    from actuator.data.rows import iter_rows_as_trained

    vision_jsonl = tmp_path / "vision.jsonl"
    vision_jsonl.write_text(
        json.dumps({"prompt": "What is this?", "completion": "A cat.", "image": "cat.png"})
        + "\n"
        + json.dumps({"instruction": "Caption", "output": "A dog.", "images": ["dog.png"]})
        + "\n"
        + json.dumps({"prompt": "Text only", "completion": "No image.", "images": []})
        + "\n",
        encoding="utf-8",
    )
    streamed = list(iter_rows_as_trained(vision_jsonl, "sft"))
    assert streamed[0]["image"] == "cat.png"
    assert streamed[1]["images"] == ["dog.png"]
    assert "messages" in streamed[1]
    assert "images" not in streamed[2]

    vision_json = tmp_path / "vision.json"
    vision_json.write_text(
        json.dumps([{"instruction": "Describe", "output": "Sky", "images": ["sky.png"]}]),
        encoding="utf-8",
    )
    assert next(iter(iter_rows_as_trained(vision_json, "sft")))["images"] == ["sky.png"]

    # An unrelated split.json (wrong schema) beside train.jsonl must NOT bypass _map.
    foreign_dir = tmp_path / "foreign"
    foreign_dir.mkdir()
    (foreign_dir / "split.json").write_text(json.dumps({"not_actuator": True}), encoding="utf-8")
    train_file = foreign_dir / "train.jsonl"
    train_file.write_text(
        json.dumps({"instruction": "Translate hi", "output": "salut"}) + "\n",
        encoding="utf-8",
    )
    mapped = list(iter_rows_as_trained(train_file, "sft"))
    assert mapped == [
        {
            "messages": [
                {"role": "user", "content": "Translate hi"},
                {"role": "assistant", "content": "salut"},
            ]
        }
    ]
