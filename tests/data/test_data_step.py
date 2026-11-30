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
