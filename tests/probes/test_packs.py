"""Probe packs, and the shape a pack has.

What a pack has to be, and what each requirement is protecting:

* **frozen and seed-pinned** — a probe set that drifts makes two runs
  incomparable while both receipts look fine;
* **deterministically scored, never an LLM judge** — a rubric that
  cannot be recomputed cannot be qualified, and an unqualifiable sensor may not
  steer;
* **provenance-carrying** — where the data came from, at which revision, by which
  method, and the digest of the bytes actually committed;
* **MaskPolicy-declaring** — the one masked-KL kernel takes an explicit
  policy, and the pack is what knows which frame its prompts are meant to be
  scored in.
"""

from __future__ import annotations

import json

import pytest

from actuator.probes import load_pack, pack_dir

SHIPPED = ("gsm8k-mini", "format-invariants", "squad-json-mini")


# ---------------------------------------------------------------------------
# frozen, small, seed-pinned
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", SHIPPED)
def test_the_committed_bytes_match_the_digest_the_manifest_records(name: str) -> None:
    """Integrity, checked on every load rather than asserted in a header."""
    pack = load_pack(name)
    assert pack.provenance.sha256.startswith("sha256:")
    assert len(pack.provenance.sha256) == len("sha256:") + 64


@pytest.mark.parametrize("name", SHIPPED)
def test_a_tampered_prompt_file_is_refused_on_load(name: str, tmp_path, monkeypatch) -> None:
    """The control for the check above: it must actually be able to fail."""
    import shutil

    src = pack_dir(name)
    dst = tmp_path / name
    shutil.copytree(src, dst)
    lines = (dst / "prompts.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["text"] = row["text"] + " (edited)"
    lines[0] = json.dumps(row)
    (dst / "prompts.jsonl").write_text("\n".join(lines) + "\n")

    from actuator.probes import load_pack_from

    with pytest.raises(ValueError) as exc:
        load_pack_from(dst)
    assert "sha256" in str(exc.value)
    assert name in str(exc.value)


# ---------------------------------------------------------------------------
# scoring: deterministic, and honest about what it could not score
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("completion", "answer", "expected"),
    [
        ("The answer is 42", "42", 1.0),
        ("The answer is 42.", "42", 1.0),
        ("so 1,234 dollars", "1234", 1.0),
        ("#### 18", "18", 1.0),
        ("42 then 7", "42", 0.0),
        ("no digits here", "42", 0.0),
        ("", "42", 0.0),
    ],
)
def test_the_final_number_rubric_is_exactly_specified(completion, answer, expected) -> None:
    """Every extraction convention is a decision; this pins each one."""
    from actuator.probes.rubrics import final_number_exact_match

    assert final_number_exact_match(completion, answer) == expected


@pytest.mark.parametrize(
    ("completion", "check", "expected"),
    [
        ('{"a": 1}', "json_object", 1.0),
        ('  {"a": 1}  ', "json_object", 1.0),
        ("[1, 2]", "json_object", 0.0),
        ("{not json}", "json_object", 0.0),
        ("[1, 2]", "json_array", 1.0),
        ("42", "bare_number", 1.0),
        ("about 42", "bare_number", 0.0),
        ("yes", "yes_no", 1.0),
        ("YES", "yes_no", 1.0),
        ("maybe", "yes_no", 0.0),
        ("one line", "single_line", 1.0),
        ("two\nlines", "single_line", 0.0),
        # Surrounding whitespace is stripped before the check: a model that emits a
        # trailing newline has still answered on one line. Interior breaks are the
        # violation. Pinned because the two are one character apart.
        ("\n  one line  \n", "single_line", 1.0),
        ("\n\nline\nbreak\n\n", "single_line", 0.0),
    ],
)
def test_the_format_rubric_is_exactly_specified(completion, check, expected) -> None:
    from actuator.probes.rubrics import format_adherence

    assert format_adherence(completion, check) == expected
