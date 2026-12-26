"""Rows held out of training: near-duplicates, leak-free splits, dataset mixing, contamination."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.quality import group_names, near_duplicate_pairs, ngram_overlap, strings
from actuator.data.rows import images
from actuator.data.rows.media import table_rows
from actuator.data.rows.types import _TRAINED, SPLIT_SCHEMA, DataRefusal, Validated, engine_missing
from actuator.errors import ActuatorRefusal

CONTAMINATION_NGRAM = 8
CONTAMINATION_THRESHOLD = 0.5
_HELD_OUT = ("dev", "unseen")
Name = tuple[str, str]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _content(row: Mapping[str, Any], shape: str) -> str:
    trained = {k: v for k, v in row.items() if k in _TRAINED[shape]}
    if row.get("images"):
        trained["images"] = [images.image_sha(image) for image in row["images"]]
    return json.dumps(trained, sort_keys=True)


def distinct_examples(rows: Sequence[Mapping[str, Any]], shape: str) -> int:
    return len({_content(row, shape) for row in rows})


def near_duplicates(
    rows: Sequence[Mapping[str, Any]], *, shape: str, threshold: float = 0.9
) -> list[int]:
    if not 0 < threshold <= 1:
        raise DataRefusal(
            f"a near-duplicate similarity is above 0 and at most 1, not {threshold:g}"
        )
    words = [
        set(_words(" ".join(strings({k: v for k, v in row.items() if k in _TRAINED[shape]}))))
        for row in rows
    ]
    shown = [tuple(map(images.image_sha, row.get("images") or ())) for row in rows]
    return [row for row, _, _ in near_duplicate_pairs(words, threshold=threshold, keys=shown)]


def names_of(row: Mapping[str, Any], prompt: str | None = None) -> list[Name]:
    from actuator.eval.heldout import group_of

    said = ((kind, group_of(row, kind)) for kind in ("session_id", "group_id", "split_key"))
    return [(kind, name) for kind, name in (*said, ("prompt", prompt)) if name is not None]


def linked(names: Iterable[Sequence[Name]]) -> list[str]:
    number: dict[Name, int] = {}
    parent: list[int] = []

    def root(at: int) -> int:
        while parent[at] != at:
            parent[at] = parent[parent[at]]
            at = parent[at]
        return at

    rows = []
    for own in names:
        at = [number.setdefault(name, len(number)) for name in own]
        parent += range(len(parent), len(number))
        roots = [root(each) for each in at]
        lo = min(roots)
        for each in roots:
            parent[each] = lo
        rows.append(at[0])
    labels = [" ".join(name) for name in number]
    return [labels[root(at)] for at in rows]


def _groups(names: Iterable[Sequence[Name]]) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for row, label in enumerate(linked(names)):
        groups.setdefault(label, []).append(row)
    return list(groups.values())


def _dealt(
    groups: list[list[int]], held: Sequence[int], seed: int, contents: Sequence[str] = ()
) -> dict[str, list[int]] | None:
    order = [(len({contents[row] for row in g}) if contents else 1, g) for g in groups]
    random.Random(seed).shuffle(order)
    least = min(filter(None, held))
    order.sort(key=lambda sized: max(sized[0], least))
    parts: dict[str, list[int]] = {"train": [], "dev": [], "unseen": []}
    lacks = dict(zip(_HELD_OUT, held, strict=True))
    for size, group in order:
        part = next((name for name, lack in lacks.items() if lack > 0), "train")
        parts[part] += group
        if part in lacks:
            lacks[part] -= size
    if (
        any(-lack > most for lack, most in zip(lacks.values(), held, strict=True))
        or not parts["train"]
    ):
        return None
    return parts


def split(
    rows: list[dict[str, Any]],
    *,
    shape: str,
    seed: int,
    dev: float,
    unseen: float,
    group_by: str | None = None,
) -> dict[str, list[int]]:
    named = None if group_by is None else group_names(rows, group_by)
    if named and None in named:
        raise DataRefusal(
            f"--group-by {group_by!r}: {named.count(None)} rows have no group, first row "
            f"{named.index(None) + 1}; fill every row's column before splitting"
        )
    contents = [_content(row, shape) for row in rows]
    names = [[("prompt", text)] for text in contents]
    if named:
        names = [[*own, ("group", g)] for own, g in zip(names, named, strict=True)]
    groups = _groups(names)
    count = len(groups)

    def sizes(n: int) -> tuple[int, int] | None:
        held = (round(n * dev), round(n * unseen))
        return held if (held[0] or not dev) and held[1] and sum(held) < n else None

    held = sizes(count)
    if held is None:
        need = next(more for more in range(count + 1, 100_000) if sizes(more))
        if group_by is not None:
            found = (
                f"You gave {count} distinct {group_by!r} groups; at least {need} groups are needed"
            )
            more = "Add more groups or adjust --dev/--unseen."
        elif shape == "tasks":
            found = f"The task set has {count} tasks; at least {need} are needed,"
            more = "Use a task set with more tasks, or hold back a larger share with --unseen."
        else:
            found = f"You gave {count} distinct examples; at least {need} are needed,"
            more = "Add more examples."
        raise DataRefusal(
            f"{found} so that the training{', development' if dev else ''} and unseen-test parts "
            f"each get one (--dev {dev}, --unseen {unseen}). {more}"
        )
    parts = (
        _dealt(
            _groups(names_of(r, t) for r, t in zip(rows, contents, strict=True)),
            held,
            seed,
            contents,
        )
        if named is None
        else None
    )
    parts = parts or _dealt(groups, held, seed)
    parts["unseen"] = list({contents[r]: r for r in sorted(parts["unseen"], reverse=True)}.values())
    return {name: sorted(part) for name, part in parts.items() if part}


def _shared(rows: Sequence[Mapping[str, Any]], parts: Mapping[str, list[int]]) -> str | None:
    held = [r for part in _HELD_OUT for r in parts.get(part, ())]
    names = {n for r in held for n in names_of(rows[r])}
    kind = next(
        (n[0] for r in (parts["train"] if names else ()) for n in names_of(rows[r]) if n in names),
        None,
    )
    return (
        f"Some held-back rows have the {kind} of a training row, so the score may be too good."
        if kind
        else None
    )


def write_split(
    rows: Validated,
    parts: Mapping[str, list[int]],
    out: str | Path,
    *,
    source: str,
    seed: int,
    fractions: Mapping[str, float],
    evals: Sequence[str] = (),
    group_by: str | None = None,
    **made: Any,
) -> dict[str, Any]:
    from actuator.eval.spec import HELDOUT, prompts_for

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folder = (out / "images").resolve()
    used = {row for part in parts.values() for row in part}
    images.copy_from_tables(rows, used, folder, table_rows)
    (out / "dev.jsonl").unlink(missing_ok=True)
    for name, part in parts.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(images.copied(rows, r, folder)) + "\n" for r in part),
            encoding="utf-8",
        )
    given = {
        **made,
        "images": rows.images,
        "tasks": rows.tasks,
        "content": rows.content,
        "copies_set_aside": len(rows.rows) - len(used),
        "split_note": _shared(rows.rows, parts),
    }
    if group_by:
        given["group_by"] = group_by
        given["group_counts"] = {
            name: len(set(group_names([rows.rows[r] for r in part], group_by)))
            for name, part in parts.items()
        }
    train = [rows.rows[r] for r in parts["train"]]
    dataset = str((out / "train.jsonl").resolve())
    record = {
        "schema": SPLIT_SCHEMA,
        "source": {
            "path": str(rows.path) if rows.shape == "tasks" else source,
            "sha256": rows.sha256,
        },
        **({} if rows.revision_verified else {"revision_verified": False}),
        "shape": rows.shape,
        "methods": list(rows.methods),
        "seed": seed,
        "fractions": dict(fractions),
        "rows": len(rows.rows),
        "unused_columns": list(rows.unused_columns),
        **{k: v for k, v in given.items() if v},
        **parts,
        "contamination": {
            spec: _covered(dataset, rows.shape, train, prompts_for(spec))
            for spec in evals
            if spec != HELDOUT
        },
    }
    (out / "split.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def _interleaved(
    trains: Sequence[list[int]], weights: Sequence[float] | None, seed: int
) -> list[int]:
    if not weights:
        return [row for train in trains for row in train]
    try:
        import datasets
    except ImportError:
        raise engine_missing("mixing datasets by weight", "the datasets library") from None
    return list(
        datasets.interleave_datasets(
            [datasets.Dataset.from_dict({"row": train}) for train in trains],
            probabilities=[w / sum(weights) for w in weights],
            seed=seed,
            stopping_strategy="first_exhausted",
        )["row"]
    )


def joined(sources: Sequence[Validated]) -> Validated:
    shape = sources[0].shape
    if any(s.shape != shape for s in sources):
        held = "; ".join(f"{s.path} holds {s.shape}" for s in sources)
        raise DataRefusal(
            f"Your datasets hold different kinds of rows ({held}), and one run trains on one; mix "
            "datasets of one kind"
        )
    if shape == "tasks":
        raise DataRefusal(
            f"{' and '.join(str(s.path) for s in sources)} are task sets, and a run trains on one; give one"
        )
    pictured = sum(s.images for s in sources)
    rows = [row for s in sources for row in s.rows]
    if pictured:
        for s in sources:
            for at, row in enumerate(s.rows, start=1):
                if "images" not in row:
                    images.check_places(row, shape, 0, f"{s.path}: row {at}")
        rows = [{"images": [], **row} for row in rows]
    digest = hashlib.sha256("".join(s.sha256 for s in sources).encode()).hexdigest()
    return Validated(
        Path(" + ".join(str(s.path) for s in sources)),
        f"sha256:{digest}",
        shape,
        rows,
        tuple(dict.fromkeys(name for s in sources for name in s.unused_columns)),
        revision_verified=all(s.revision_verified for s in sources),
        images=pictured,
        content=images.json_digest([s.content for s in sources]) if pictured else None,
        digests=tuple(d for s in sources for d in s.digests or ((),) * len(s.rows))
        if pictured
        else (),
        tables=tuple(t for s in sources for t in s.tables),
        auto_mapped={k: v for s in sources for k, v in s.auto_mapped.items()},
    )


def mixed(
    train: Sequence[int],
    sources: Sequence[Validated],
    *,
    weights: Sequence[float] | None,
    seed: int,
) -> tuple[list[int], dict[str, Any]]:
    about = []
    trains = []
    first = 0
    for source, weight in zip(sources, weights or [None] * len(sources), strict=True):
        own = [row for row in train if first <= row < first + len(source.rows)]
        first += len(source.rows)
        if not own:
            raise DataRefusal(
                f"{source.path}: none of its rows is left to train on, since each copies one of "
                "another dataset or is held back; leave this dataset out"
            )
        trains.append(own)
        known = {"path": str(source.path), "sha256": source.sha256, "rows": len(source.rows)}
        about.append(known | ({"weight": weight} if weight else {}) | {"train": len(own)})
    order = _interleaved(trains, weights, seed)
    for source, own in zip(about, trains, strict=True):
        source["mixed"] = len({*own} & {*order})
    return order, {
        "strategy": "interleave_under" if weights else "concat",
        "seed": seed,
        "sources": about,
    }


def _prompt_side(row: Mapping[str, Any], shape: str) -> list[str]:
    if shape == "text":
        return [row["text"]] if isinstance(row.get("text"), str) else []
    if shape in ("retrieval-pairs", "scored-pairs"):
        asked = (row.get(name) for name in ("query", "anchor", "sentence1", "question"))
        return [text for text in asked if isinstance(text, str) and text.strip()][:1]
    prompt = row.get("messages" if shape == "messages" else "prompt")
    if isinstance(prompt, str):
        return [prompt]
    turns = prompt if isinstance(prompt, list) else ()
    said = [t.get("content") for t in turns if isinstance(t, dict) and t.get("role") == "user"]
    return [" ".join(strings(c)) for c in said if isinstance(c, (str, list))]


def _covered(
    dataset: str, shape: str, rows: Sequence[Mapping[str, Any]], prompts: Sequence[str]
) -> dict[str, Any]:
    method = f"{CONTAMINATION_NGRAM}gram-coverage>{CONTAMINATION_THRESHOLD:g}"
    if shape == "tasks":
        return {
            "method": method,
            "dataset": dataset,
            "training_rows_checked": 0,
            "overlapping_items": 0,
            "status": "not_checked",
            "reason": f"{dataset} holds a task set whose instructions are not read",
        }
    texts = ((at, text) for at, row in enumerate(rows) for text in _prompt_side(row, shape))
    shares = ngram_overlap(prompts, texts, n=CONTAMINATION_NGRAM)
    best = {item: max(found.items(), key=lambda kv: kv[1]) for item, found in shares.items()}
    matches = [
        {"item": item, "row": row, "score": round(share, 4), "prompt": prompts[item][:120]}
        for item, (row, share) in sorted(best.items())
        if share > CONTAMINATION_THRESHOLD
    ]
    over = {r for found in shares.values() for r, s in found.items() if s > CONTAMINATION_THRESHOLD}
    return {
        "method": method,
        "dataset": dataset,
        "training_rows_checked": len(rows),
        "overlapping_items": len(matches),
        "status": "overlap" if matches else "clean",
        "reason": None,
        "overlapping_rows": sorted(over),
        "max_score": round(max((share for _, share in best.values()), default=0.0), 4),
        "matches": matches,
    }


def contamination(dataset: str, prompts: Sequence[str]) -> dict[str, Any]:
    from actuator.data.rows import validate
    from actuator.recipes.pipeline import local_dataset_path

    method = f"{CONTAMINATION_NGRAM}gram-coverage>{CONTAMINATION_THRESHOLD:g}"

    def not_checked(reason: str) -> dict[str, Any]:
        return {
            "method": method,
            "dataset": dataset,
            "training_rows_checked": 0,
            "overlapping_items": 0,
            "status": "not_checked",
            "reason": reason,
        }

    try:
        path = local_dataset_path(dataset)
        if path is None:
            return not_checked(f"transform.dataset {dataset!r} is a Hub id")
        dataset = str(path.resolve())
        rows = validate(path)
    except (OSError, ValueError, ActuatorRefusal) as exc:
        return not_checked(f"{dataset} unreadable: {type(exc).__name__}: {exc}")
    return _covered(dataset, rows.shape, rows.rows, prompts)
