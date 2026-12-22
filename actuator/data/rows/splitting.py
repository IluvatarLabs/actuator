"""Near-duplicate filtering, multi-source mixing, group-stratified splitting, and Tulu 3 decontamination."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data._synth import pop_known_options
from actuator.data.rows.formats import validate
from actuator.data.rows.media import (
    _image_sha,
    _placed,
    _sha256_json,
    _suffix,
    _table_rows,
    _written,
)
from actuator.data.rows.types import (
    _TRAINED,
    CONTAMINATION_NGRAM,
    CONTAMINATION_THRESHOLD,
    SPLIT_SCHEMA,
    DataRefusal,
    Validated,
)
from actuator.errors import ActuatorRefusal, install_command

_METHOD = f"{CONTAMINATION_NGRAM}gram-coverage>{CONTAMINATION_THRESHOLD:g}"
_WRITE_SPLIT_DEFAULTS: dict[str, Any] = {
    "evals": (),
    "columns": None,
    "mix": None,
    "near_duplicates": None,
    "system_prompt": None,
    "group_by": None,
}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [t for k, v in value.items() if k not in ("role", "type") for t in _texts(v)]
    if isinstance(value, list):
        return [t for item in value for t in _texts(item)]
    return []


def _content(row: Mapping[str, Any], shape: str) -> str:
    trained = {k: v for k, v in row.items() if k in _TRAINED[shape]}
    if row.get("images"):
        trained["images"] = [_image_sha(img) for img in row["images"]]
    return json.dumps(trained, sort_keys=True)


def distinct_examples(rows: Sequence[Mapping[str, Any]], shape: str) -> int:
    """Count distinct examples in ``rows`` by trained content and image bytes."""
    return len({_content(row, shape) for row in rows})


def near_duplicates(
    rows: Sequence[Mapping[str, Any]], *, shape: str, threshold: float = 0.9
) -> list[int]:
    """Return indices of near-duplicate rows via datasketch MinHash LSH."""
    if not 0 < threshold <= 1:
        raise DataRefusal(
            f"a near-duplicate similarity of {threshold:g} is not a share: give one above 0 and "
            "at most 1 (0.9 leaves out rows sharing nearly all their words)"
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
    pictures: dict[int, list[str]] = {}
    dropped: list[int] = []
    for number, row in enumerate(rows):
        trained = {k: v for k, v in row.items() if k in _TRAINED[shape]}
        sketch = MinHash(num_perm=128)
        for word in sorted(set(_words(" ".join(_texts(trained))))):
            sketch.update(word.encode("utf-8"))
        images = [_image_sha(img) for img in row.get("images") or ()]
        if any(
            pictures[other] == images and sketch.jaccard(kept[other]) >= threshold
            for other in index.query(sketch)
        ):
            dropped.append(number)
            continue
        index.insert(number, sketch)
        kept[number], pictures[number] = sketch, images
    return dropped


def _interleaved(
    trains: Sequence[list[int]], weights: Sequence[float] | None, seed: int
) -> list[int]:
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
        [datasets.Dataset.from_dict({"i": t}) for t in trains],
        probabilities=[w / total for w in weights],
        seed=seed,
        stopping_strategy="first_exhausted",
    )
    return list(picked["i"])


def mix(
    sources: Sequence[Validated],
    parts: Sequence[Mapping[str, list[int]]],
    *,
    weights: Sequence[float] | None,
    seed: int,
) -> tuple[Validated, dict[str, list[int]], dict[str, Any]]:
    """Combine several pre-split sources into one leak-free mixed split."""
    if len({r.shape for r in sources}) > 1:
        held = "; ".join(f"{r.path} holds {r.shape}" for r in sources)
        raise DataRefusal(
            (
                f"Your datasets hold different kinds of rows ({held}), and one run trains one "
                "method on one kind. Mix datasets of one kind"
            )
        )
    shape = sources[0].shape
    if shape == "tasks":
        raise DataRefusal(
            (
                f"{' and '.join(str(r.path) for r in sources)} are task sets, and a run "
                "trains on one task set, whose rows name the tasks of its one folder; give "
                "one"
            )
        )

    offsets = [sum(len(r.rows) for r in sources[:i]) for i in range(len(sources))]
    held_out: dict[str, int] = {}
    for num, (src, cut) in enumerate(zip(sources, parts, strict=True)):
        for name in ("dev", "unseen"):
            for i in cut.get(name, ()):
                held_out.setdefault(_content(src.rows[i], shape), num)

    trains: list[list[int]] = []
    left_out: list[int] = []
    for num, (src, cut) in enumerate(zip(sources, parts, strict=True)):
        kept = [i for i in cut["train"] if held_out.get(_content(src.rows[i], shape), num) == num]
        left_out.append(len(cut["train"]) - len(kept))
        if not kept:
            raise DataRefusal(
                (
                    f"{src.path}: none of its training rows is left once the copies of the "
                    "other datasets' held-out rows are left out; it adds nothing to train on"
                )
            )
        trains.append([offsets[num] + i for i in kept])

    order = _interleaved(trains, weights, seed)
    digest = hashlib.sha256("".join(s.sha256 for s in sources).encode()).hexdigest()
    images = sum(s.images for s in sources)
    rows: list[dict[str, Any]] = []
    for src in sources:
        for num, row in enumerate(src.rows, start=1):
            if images and "images" not in row:
                _placed(row, shape, 0, src.path, num)
                row = {**row, "images": []}
            rows.append(row)

    mixed = Validated(
        Path(" + ".join(str(s.path) for s in sources)),
        "sha256:" + digest,
        shape,
        rows,
        tuple(dict.fromkeys(c for s in sources for c in s.unused_columns)),
        revision_verified=all(s.revision_verified for s in sources),
        images=images,
        content=_sha256_json([s.content for s in sources]) if images else None,
        digests=tuple(r for s in sources for r in (s.digests or ((),) * len(s.rows)))
        if images
        else (),
        tables=tuple(t for s in sources for t in s.tables),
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
                "path": str(src.path),
                "sha256": src.sha256,
                "rows": len(src.rows),
                **({"weight": weights[n]} if weights else {}),
                **{name: len(p.get(name, ())) for name in ("train", "dev", "unseen")},
                "left_out_as_held_out_elsewhere": left_out[n],
                "mixed": sum(offsets[n] <= i < offsets[n] + len(src.rows) for i in order),
            }
            for n, (src, p) in enumerate(zip(sources, parts, strict=True))
        ],
    }
    return mixed, out, record


def _normalize_group_key(val: Any) -> str:
    return val.strip() if isinstance(val, str) else str(val)


def _is_missing_group(val: Any) -> bool:
    return (
        val is None
        or (isinstance(val, str) and not val.strip())
        or (isinstance(val, float) and math.isnan(val))
    )


def _grouped_order(
    rows: list[dict[str, Any]], shape: str, group_by: str
) -> tuple[list[list[int]], list[str]]:
    all_cols = list(dict.fromkeys(k for r in rows for k in r))
    if group_by not in all_cols:
        raise DataRefusal(
            (
                f"--group-by {group_by!r}: column not found in dataset (available columns: "
                f"{', '.join(all_cols)})"
            )
        )
    missing = [i + 1 for i, r in enumerate(rows) if _is_missing_group(r.get(group_by))]
    if missing:
        raise DataRefusal(
            f"--group-by {group_by!r}: row {missing[0]} has an empty, missing, or NaN group "
            f"value ({len(missing)} row(s) missing); fill every row's {group_by!r} before splitting"
        )
    parent = list(range(len(rows)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra != rb:
            parent[rb] = ra

    first_g: dict[str, int] = {}
    first_c: dict[str, int] = {}
    contents: list[str] = []
    for idx, row in enumerate(rows):
        gkey = _normalize_group_key(row[group_by])
        ckey = _content(row, shape)
        contents.append(ckey)
        if gkey in first_g:
            _union(first_g[gkey], idx)
        else:
            first_g[gkey] = idx
        if ckey in first_c:
            _union(first_c[ckey], idx)
        else:
            first_c[ckey] = idx
    grouped: dict[int, list[int]] = {}
    for idx in range(len(rows)):
        grouped.setdefault(_find(idx), []).append(idx)
    return list(grouped.values()), contents


def split(
    rows: list[dict[str, Any]],
    *,
    shape: str,
    seed: int,
    dev: float,
    unseen: float,
    group_by: str | None = None,
) -> dict[str, list[int]]:
    """Split row indices into train/dev/unseen with zero duplicate or group leakage."""
    if group_by is not None:
        order, contents = _grouped_order(rows, shape, group_by)
    else:
        groups: dict[str, list[int]] = {}
        for idx, row in enumerate(rows):
            groups.setdefault(_content(row, shape), []).append(idx)
        order = list(groups.values())
        contents = []
    random.Random(seed).shuffle(order)

    def fits(n: int) -> bool:
        n_d = round(n * dev)
        n_u = round(n * unseen)
        return (n_d >= 1 or dev == 0) and n_u >= 1 and n_d + n_u < n

    if not fits(len(order)):
        need = next(n for n in range(len(order) + 1, 100_000) if fits(n))
        held = (
            "training and unseen-test parts"
            if dev == 0
            else "training, development and unseen-test parts"
        )
        if group_by is not None:
            raise DataRefusal(
                (
                    f"You gave {len(order)} distinct {group_by!r} groups; at least {need} "
                    f"groups are needed so that the {held} each get one (--dev {dev}, "
                    f"--unseen {unseen}). Add more groups or adjust --dev/--unseen."
                )
            )
        if shape == "tasks":
            raise DataRefusal(
                (
                    f"The task set has {len(order)} tasks; at least {need} are needed, so "
                    f"that the {held} each get one (--dev {dev}, --unseen {unseen}). Use a "
                    "task set with more tasks, or hold back a larger share with --unseen."
                )
            )
        raise DataRefusal(
            (
                f"You gave {len(order)} distinct examples; at least {need} are needed, so "
                f"that the {held} each get one (--dev {dev}, --unseen {unseen}). Add more "
                "examples."
            )
        )

    n_dev = round(len(order) * dev)
    n_unseen = round(len(order) * unseen)
    if group_by is not None:
        unseen_groups: list[list[int]] = []
        seen_c: set[str] = set()
        for group in order[n_dev : n_dev + n_unseen]:
            kept_g = [i for i in group if contents[i] not in seen_c and not seen_c.add(contents[i])]
            unseen_groups.append(kept_g)
    else:
        unseen_groups = [g[:1] for g in order[n_dev : n_dev + n_unseen]]
    parts = {
        "train": order[n_dev + n_unseen :],
        **({"dev": order[:n_dev]} if n_dev else {}),
        "unseen": unseen_groups,
    }
    return {name: sorted(i for grp in grps for i in grp) for name, grps in parts.items()}


def _held(rows: Validated, index: int, folder: Path) -> dict[str, Any]:
    row = rows.rows[index]
    if not row.get("images"):
        return row
    named: list[str] = []
    for image, sha in zip(row["images"], rows.digests[index], strict=True):
        if isinstance(image, Mapping):
            file = folder / f"{sha}{image['suffix']}"
        else:
            file = folder / f"{sha}{_suffix(image)}"
            _written(file, lambda staged, source=image: shutil.copyfile(source, staged))
        named.append(str(file))
    return {**row, "images": named}


def _from_tables(rows: Validated, parts: Mapping[str, list[int]], folder: Path) -> None:
    wanted: dict[str, set[Path]] = {}
    for indices in parts.values():
        for idx in indices:
            for image in rows.rows[idx].get("images") or ():
                if isinstance(image, Mapping):
                    file = folder / f"{image['sha256']}{image['suffix']}"
                    if not file.is_file():
                        wanted.setdefault(image["sha256"], set()).add(file)
    for table, keys in rows.tables:
        for row in _table_rows(table) if wanted else ():
            for key in keys:
                val = row.get(key)
                for entry in val if isinstance(val, list) else [val]:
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
            "were read (it changed while the split was being written), so the split was not written; run it again"
        )


def write_split(
    rows: Validated,
    parts: Mapping[str, list[int]],
    out: str | Path,
    *,
    source: str,
    seed: int,
    fractions: Mapping[str, float],
    **options: Any,
) -> dict[str, Any]:
    """Write ``train.jsonl``/``dev.jsonl``/``unseen.jsonl`` and ``split.json`` under ``out``."""
    opts = pop_known_options(options, _WRITE_SPLIT_DEFAULTS, "write_split")
    evals = opts["evals"]
    columns = opts["columns"]
    mix_rec = opts["mix"]
    near_dup = opts["near_duplicates"]
    sys_prompt = opts["system_prompt"]
    group_by = opts["group_by"]

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    folder = (out_path / "images").resolve()
    _from_tables(rows, parts, folder)
    (out_path / "dev.jsonl").unlink(missing_ok=True)
    for name, indices in parts.items():
        (out_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(_held(rows, i, folder)) + "\n" for i in indices), encoding="utf-8"
        )
    set_aside = len(rows.rows) - len({i for indices in parts.values() for i in indices})
    record = {
        "schema": SPLIT_SCHEMA,
        "source": {
            "path": str(rows.path) if rows.shape == "tasks" else source,
            "sha256": rows.sha256,
        },
        **({} if rows.revision_verified else {"revision_verified": False}),
        **({"columns": dict(columns)} if columns else {}),
        "shape": rows.shape,
        "methods": list(rows.methods),
        "seed": seed,
        "fractions": dict(fractions),
        "rows": len(rows.rows),
        "unused_columns": list(rows.unused_columns),
        **({"images": rows.images} if rows.images else {}),
        **({"tasks": rows.tasks} if rows.tasks else {}),
        **({"content": rows.content} if rows.content else {}),
        **({"mix": dict(mix_rec)} if mix_rec else {}),
        **({"near_duplicates": dict(near_dup)} if near_dup else {}),
        **({"system_prompt": sys_prompt} if sys_prompt else {}),
        **(
            {
                "group_by": group_by,
                "group_counts": {
                    n: len({_normalize_group_key(rows.rows[i][group_by]) for i in idx})
                    for n, idx in parts.items()
                },
            }
            if group_by
            else {}
        ),
        **({"copies_set_aside": set_aside} if set_aside > 0 else {}),
        **parts,
        "contamination": (
            decontaminate(
                out_path / "train.jsonl",
                list(evals),
                shape=rows.shape,
                rows=[rows.rows[i] for i in parts["train"]],
            )
            if evals
            else {}
        ),
    }
    (out_path / "split.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def decontaminate(
    train: str | Path, specs: list[str], *, shape: str, rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Run Tulu 3 8-gram contamination checks against each evaluation in ``specs``."""
    from actuator.eval.spec import HELDOUT, prompts_for

    dataset = str(Path(train).resolve())
    return {
        spec: _covered(dataset, shape, rows, prompts_for(spec)) for spec in specs if spec != HELDOUT
    }


def _not_checked(dataset: str, reason: str) -> dict[str, Any]:
    return {
        "method": _METHOD,
        "dataset": dataset,
        "training_rows_checked": 0,
        "overlapping_items": 0,
        "status": "not_checked",
        "reason": reason,
    }


def contamination(dataset: str, prompts: Sequence[str]) -> dict[str, Any]:
    """Check whether a local dataset's training prompts overlap ``prompts`` by Tulu 3's criterion."""
    from actuator.recipes.pipeline import local_dataset_path

    resolved = dataset
    try:
        path = local_dataset_path(dataset)
        if path is None:
            return _not_checked(
                dataset,
                f"transform.dataset {dataset!r} is a Hub dataset id, so its rows were not read",
            )
        resolved = str(path.resolve())
        read = validate(path)
    except (OSError, ValueError, ActuatorRefusal) as exc:
        return _not_checked(resolved, f"{resolved} could not be read: {type(exc).__name__}: {exc}")
    return _covered(resolved, read.shape, read.rows, prompts)


def _prompt_side(row: Mapping[str, Any], shape: str) -> list[str]:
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
    texts: list[str] = []
    for turn in prompt if isinstance(prompt, list) else ():
        if not (isinstance(turn, dict) and turn.get("role") == "user"):
            continue
        content = turn.get("content")
        if isinstance(content, list):
            content = " ".join(
                p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        if isinstance(content, str):
            texts.append(content)
    return texts


def _covered(
    dataset: str, shape: str, rows: Sequence[Mapping[str, Any]], prompts: Sequence[str]
) -> dict[str, Any]:
    if shape == "tasks":
        return _not_checked(
            dataset,
            f"{dataset} holds a task set's tasks, whose instructions this check does not read",
        )
    n = CONTAMINATION_NGRAM
    words = [_words(p) for p in prompts]
    where: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for item, tokens in enumerate(words):
        for first in range(len(tokens) - n + 1):
            where.setdefault(tuple(tokens[first : first + n]), []).append((item, first))
    best: dict[int, tuple[float, int]] = {}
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
        "overlapping_rows": above,
        "max_score": round(max((s for s, _ in best.values()), default=0.0), 4),
        "matches": matches,
    }
