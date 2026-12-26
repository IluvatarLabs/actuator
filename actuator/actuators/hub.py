"""The Hugging Face Hub: upload a model with the card its run earned, upload a checked dataset, and
search datasets."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.io.atomic import iter_jsonl_text
from actuator.recipes.traits import _read_json_dict

HARNESS_ADAPTER_TAG = "harness-adapter"
_COMPARED_ROWS = 5000
_HARNESS_KINDS = {"harness_adapter", "harness_refine", "coopt", "bundle", "harness_patch"}
_BUNDLE = "bundle_manifest.json"
_HELD = (
    "This run's gate blocked export, and the model was uploaded anyway "
    "(`actuator push --export-anyway`)."
)
_COMMERCIAL = (
    "mit",
    "apache",
    "bsd",
    "isc",
    "unlicense",
    "wtfpl",
    "zlib",
    "mpl-2.0",
    "cc-by",
    "cc0",
    "odc-by",
    "cdla-permissive",
)
_RECORDS = {
    "readme.md": False,
    "manifest.json": True,
    "plan.json": True,
    "eval_plan.json": True,
    "generation.json": True,
    "split.json": True,
    "paired_all.jsonl": False,
}
_ROWS_FIRST = (
    "train.jsonl",
    "train_no_sysprompt.jsonl",
    "sft.jsonl",
    "generated.jsonl",
    "dpo.jsonl",
)
_RECIPE_FITS = (
    (
        ("dpo", "orpo", "kto", "preference", "rlhf", "ultrafeedback", "helpsteer"),
        "dpo / orpo / kto (preference)",
    ),
    (("vision", "vqa", "image", "multimodal", "llava", "ocr"), "sft (vision)"),
    (
        ("gsm8k", "math", "code", "humaneval", "mbpp", "reasoning", "rlvr", "grpo"),
        "grpo / sft (verifiable rl)",
    ),
    (("safety", "guard", "refusal", "xstest", "harm"), "safety eval / circuit-breaker"),
    (("bio", "med", "pubmed", "chem", "science", "genom"), "sft / grpo (science)"),
)
_SIZES = (
    (1_000, "n<1K"),
    (10_000, "1K<n<10K"),
    (100_000, "10K<n<100K"),
    (1_000_000, "100K<n<1M"),
    (10_000_000, "1M<n<10M"),
)


def _open_hub_repo(repo_id: str, *, repo_type: str | None, private: bool) -> tuple[Any, str, str]:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi()
    try:
        url = api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) not in (401, 403):
            raise
        raise ActuatorRefusal(
            f"Hub refused write to {repo_id}: run `hf auth login` with a write token."
        ) from exc
    if private and api.repo_info(url.repo_id, repo_type=repo_type).private is False:
        raise ActuatorRefusal(
            f"{url.repo_id} is already public on the Hub; pass --public or choose another repo."
        )
    return api, url.repo_id, str(url)


def _needs_hub() -> None:
    if importlib.util.find_spec("huggingface_hub") is None:
        raise ActuatorRefusal(
            f"Pushing to Hub requires huggingface_hub: pip install huggingface_hub (or {install_command('trl')}).",
            code="addon_missing",
        )


def _upload_source(given: Path, *, export_anyway: bool) -> tuple[Path, Path | None, bool]:
    """The folder to upload, the run that describes it, and whether that run's gate held it."""
    from actuator.actuators.quantize import (
        held_back_by,
        kept_model,
        refuse_held,
        run_adapter,
        run_export_with_state,
    )

    folder = given
    run = None
    if (given / "receipt.json").is_file() and not (given / _BUNDLE).is_file():
        kept = kept_model(given)
        if kept is not None:
            folder = kept[0]
        elif (given / "bundle" / _BUNDLE).is_file():
            folder = given / "bundle"
            run = given
        else:
            raise ActuatorRefusal(f"Run in {given} kept no model to upload.")
    verified = None
    if (folder / _BUNDLE).is_file():
        run = run or next(
            (h for h in (folder, folder.parent) if (h / "receipt.json").is_file()), folder
        )
    else:
        verified = run_adapter(folder, export_anyway=export_anyway) or run_export_with_state(
            folder, export_anyway=export_anyway
        )
    if verified is not None:
        run, folder, held = verified
    else:
        blocker = held_back_by(folder)
        held = blocker is not None
        if blocker is not None:
            refuse_held(blocker, folder, export_anyway=export_anyway)
            run = run or blocker
    if export_anyway and not held:
        raise ActuatorRefusal(f"--export-anyway only applies to held-back runs, not {given}.")
    if not folder.is_dir() or not any(folder.iterdir()):
        raise ActuatorRefusal(f"{given} is not a non-empty model directory.")
    return folder, run, held


def _card_tags(*folders: Path) -> list[str]:
    import yaml
    from huggingface_hub import metadata_load

    tags: list[str] = []
    for card in (f / n for f in folders for n in ("README.md", "adapter/README.md")):
        if card.is_file():
            with contextlib.suppress(OSError, ValueError, yaml.YAMLError):
                found = (metadata_load(card) or {}).get("tags")
                tags += [str(t) for t in found] if isinstance(found, list) else []
    return tags


def _is_harness(receipt: Mapping[str, Any], tags: Sequence[str], *folders: Path) -> bool:
    run = receipt.get("run") or {}
    exp = receipt.get("export") or {}
    steps = (s.get("kind") for s in receipt.get("pipeline_steps") or ())
    made = (receipt.get("artifact_kind"), exp.get("artifact_kind"), exp.get("format"))
    if receipt.get("harness_verdict") or run.get("harness") or HARNESS_ADAPTER_TAG in tags:
        return True
    if not _HARNESS_KINDS.isdisjoint((run.get("transform"), *made, *steps)):
        return True
    return any(
        (f / n).exists() for f in folders for n in (_BUNDLE, f"bundle/{_BUNDLE}", "harness_patch")
    )


def _model_card(folder: Path, run: Path, repo_id: str, *, held: bool) -> str:
    """The card of an upload: what its run's receipt says, else its harness bundle, else converted."""
    from huggingface_hub import ModelCardData

    from actuator.actuators.quantize import is_adapter
    from actuator.audit import narrate
    from actuator.audit.receipt import read_receipt, verify_receipt
    from actuator.eval.harness_verdict import read_trained_reasoning
    from actuator.harness.contracts import normalize_reasoning, reasoning_advice
    from actuator.recipes.schema import hub_source

    has_adapter = is_adapter(folder) or (folder / "adapter" / "adapter_config.json").is_file()
    home = next((h for h in (run, run / "against-1") if (h / "receipt.json").is_file()), None)
    facts: dict[str, Any] = {"library_name": "peft" if has_adapter else "transformers"}
    tags = ["actuator", *(["lora"] if has_adapter else [])]
    known = _card_tags(folder, run)
    if home is not None:
        receipt = read_receipt(home)
        _, problems = verify_receipt(home, receipt)
        trained = receipt.get("run") or {}
        method = str(trained.get("transform") or "")
        model = str(trained.get("model") or "").strip()
        base, rev = hub_source(model) if model and model != "-" else ("", None)
        origin = ""
        if base and not Path(base).expanduser().is_dir():
            facts["base_model"] = base
            at = f" (revision `{rev}`)" if rev else ""
            origin = f"Trained from [{base}](https://huggingface.co/{base}){at}{f' by {method}' if method else ''}."
        tags.append(method)
        advice = ""
        if _is_harness(receipt, known, folder, run):
            tags.append(HARNESS_ADAPTER_TAG)
            if has_adapter:
                told = (receipt, receipt.get("harness_verdict") or {})
                recorded = [d["trained_reasoning"] for d in told if "trained_reasoning" in d]
                facts["trained_reasoning"] = normalize_reasoning(
                    next(filter(None, recorded), None) or read_trained_reasoning(folder)
                )
                advice = "" if recorded else (reasoning_advice(facts["trained_reasoning"]) or "")
        whole = any((folder / n).is_file() for n in ("config.json", "adapter_config.json"))
        patched = not whole and any(
            (folder / n).exists() for n in ("patch_metadata.json", "patch.diff", "harness_patch")
        )
        if not has_adapter and (receipt.get("artifact_kind") == "harness_patch" or patched):
            del facts["library_name"]
        said = [
            origin,
            narrate.PLAIN_UNVERIFIED if problems else "",
            *narrate.render_receipt_plain(receipt),
            advice,
        ]
    elif (run / _BUNDLE).is_file():
        verdict = _read_json_dict(run / "verdict.json")
        said = [] if verdict is None else list(narrate.plain_harness_verdict(verdict))
        tags.append(HARNESS_ADAPTER_TAG)
        origin = ""
        if not has_adapter:
            del facts["library_name"]
        else:
            cfgs = (run / "adapter_config.json", run / "adapter" / "adapter_config.json")
            base = next(
                (
                    b
                    for b in (
                        (_read_json_dict(c) or {}).get("base_model_name_or_path") for c in cfgs
                    )
                    if b and not Path(b).expanduser().is_dir()
                ),
                None,
            )
            if base:
                facts["base_model"] = base
                origin = f"Built on [{base}](https://huggingface.co/{base}) with Actuator."
            facts["trained_reasoning"] = normalize_reasoning(read_trained_reasoning(run))
            if "trained_reasoning" not in (verdict or {}):
                said.append(reasoning_advice(facts["trained_reasoning"]) or "")
        said = [
            origin,
            *(said if any(said) else ["Coupled harness delivery bundle verified with Actuator."]),
        ]
    else:
        said = ["" if held else "Converted with Actuator."]
        tags.append("convert")
        known = []
    said.insert(1, _HELD if held else "")
    facts["tags"] = list(dict.fromkeys(t for t in (*tags, *known) if t))
    body = "\n\n".join(t for t in said if t)
    return f"---\n{ModelCardData(**facts).to_yaml()}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}\n"


def push(
    artifact_dir: str | Path, repo_id: str, *, private: bool = True, export_anyway: bool = False
) -> str:
    """Upload a model, adapter, run or bundle folder; returns its address on the Hub."""
    from actuator.runtime.launch import TRAINING_LOG

    _needs_hub()
    folder, run, held = _upload_source(Path(artifact_dir).expanduser(), export_anyway=export_anyway)
    card = None if run is None else _model_card(folder, run, repo_id, held=held)
    api, repo, url = _open_hub_repo(repo_id, repo_type=None, private=private)
    print(f"  uploading {folder} to {repo} ({'private' if private else 'public'})", flush=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=folder,
        commit_message="Upload with actuator push",
        ignore_patterns=[TRAINING_LOG, f"*/{TRAINING_LOG}"],
    )
    if card is not None:
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo,
            commit_message="Model card from the run's receipt",
        )
    return url


def _dataset_files(path: Path) -> list[Path]:
    """The files of rows in ``path``, the one the card describes first."""
    from actuator.data.rows import SUFFIXES

    if path.is_file():
        return [path]
    if not path.is_dir():
        gone = "not a readable dataset file or directory" if path.exists() else "dataset not found"
        raise ActuatorRefusal(f"{path}: {gone}")
    left = (".partial", ".filter.json", ".review.json")
    files = [
        f
        for f in path.iterdir()
        if f.is_file()
        and f.suffix.lower() in SUFFIXES
        and f.name.lower() not in _RECORDS
        and not f.name.lower().endswith(left)
    ]
    if not files:
        raise ActuatorRefusal(f"{path}: directory holds no dataset files")
    kinds = (".jsonl", ".parquet", ".csv", ".json", ".txt", ".md")
    return sorted(
        files,
        key=lambda f: (
            _ROWS_FIRST.index(f.name) if f.name in _ROWS_FIRST else len(_ROWS_FIRST),
            kinds.index(f.suffix.lower()),
            f.name,
        ),
    )


def _dataset_card(repo_id: str, info: Mapping[str, Any], source: str) -> str:
    import yaml

    from actuator.data.quality import quality_facts

    name = repo_id.split("/", 1)[1]
    rows = info["rows"]
    tasks = {
        "messages": ["text-generation", "conversational"],
        "prompt-completion": ["question-answering", "text-generation"],
    }
    front = {
        "pretty_name": name,
        "license": info["license"],
        "size_categories": [next((label for limit, label in _SIZES if rows < limit), "n>10M")],
        "task_categories": tasks.get(info["shape"], ["text-generation"]),
        "tags": ["actuator", info["shape"], *info["methods"]],
    }
    quality_block = ""
    if info["quality"]:
        told = "\n".join(
            f"- **{k[0].upper()}{k[1:]}:** {v}" for k, v in quality_facts(info["quality"]).items()
        )
        quality_block = f"## Quality Report\n\n{told}\n\n"
    methods = ", ".join(f"`{m}`" for m in info["methods"])
    return (
        f"---\n{yaml.safe_dump(front, sort_keys=False).strip()}\n---\n\n# {name}\n\n"
        f"Dataset validated with [Actuator](https://github.com/IluvatarLabs/actuator).\n\n"
        f"| Field | Value |\n| --- | --- |\n"
        f"| Repository | `{repo_id}` |\n| Rows | {rows} |\n| Format | `{info['shape']}` |\n"
        f"| Compatible methods | {methods} |\n| License | `{info['license']}` |\n"
        f"| Source digest | `{info['sha256']}` |\n\n{quality_block}"
        f"## Provenance\n\n- Prepared from `{source}`.\n"
    )


def _raw_rows(file: Path) -> Iterator[Any]:
    if file.suffix.lower() not in (".json", ".jsonl"):
        from actuator.data.rows import iter_rows

        yield from iter_rows(file)
        return
    text = file.read_text(encoding="utf-8-sig")
    for part in iter_jsonl_text(text) if file.suffix.lower() == ".jsonl" else [text]:
        try:
            value = json.loads(part)
        except ValueError:
            value = {"text": part}
        yield from value if isinstance(value, list) else [value]


def _privacy_scan(files: Sequence[Path], card: str) -> dict[str, Any]:
    from actuator.data.quality import detect_encrypted_reasoning_blocks, scan_dataset_pii

    pii_total = 0
    pii_rows = 0
    enc_blocks = 0
    enc_rows = 0
    counts: Counter[str] = Counter()
    flagged: list[str] = []
    sources = [*((f.name, _raw_rows(f)) for f in files), ("README.md", iter([{"text": card}]))]
    for name, held in sources:
        rows = [r if isinstance(r, Mapping) else {"value": r} for r in held]
        pii = scan_dataset_pii(rows)
        sealed = [len(b) for b in map(detect_encrypted_reasoning_blocks, rows) if b]
        pii_total += pii["total_findings"]
        pii_rows += pii["affected_rows"]
        enc_blocks += sum(sealed)
        enc_rows += len(sealed)
        counts.update({k: c for k, c in pii["counts"].items() if c})
        if pii["total_findings"] or sealed:
            flagged.append(name)
    return {
        "has_findings": bool(flagged),
        "total_pii_findings": pii_total,
        "rows_with_pii": pii_rows,
        "pii_counts": dict(counts),
        "encrypted_reasoning_blocks": enc_blocks,
        "rows_with_encrypted_reasoning": enc_rows,
        "flagged_files": flagged,
    }


def push_dataset_to_hub(
    path: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    license_id: str = "apache-2.0",
    dry_run: bool = False,
    allow_pii: bool = False,
) -> dict[str, Any]:
    """Validate a dataset, write its card, refuse private data in it, then upload it."""
    from actuator.data.quality import curate_dataset
    from actuator.data.rows import validate

    repo = repo_id.strip()
    if len(repo.split("/")) != 2 or not all(p.strip() for p in repo.split("/")):
        raise ActuatorRefusal(f"{repo_id!r}: dataset repo_id must be 'owner/dataset-name'")
    source = Path(path).expanduser()
    files = _dataset_files(source)
    checked = validate(files[0])
    rows = len(checked.rows)
    _, quality = curate_dataset(checked.rows, check_near_duplicates=rows <= _COMPARED_ROWS)
    for other in files[1:]:
        with contextlib.suppress(ActuatorRefusal, OSError, ValueError):
            rows += len(validate(other).rows)
    made = {
        "dry_run": dry_run,
        "repo_id": repo,
        "repo_type": "dataset",
        "private": bool(private),
        "license": license_id,
        "rows": rows,
        "shape": str(checked.shape),
        "methods": list(checked.methods),
        "files": sorted(f.name for f in files),
        "quality": quality,
    }
    card = _dataset_card(repo, {**made, "sha256": checked.sha256}, source.name)
    records = [source / n for n, scanned in _RECORDS.items() if scanned and (source / n).is_file()]
    scan = _privacy_scan([*files, *records], card)
    if scan["has_findings"] and not allow_pii:
        raise ActuatorRefusal(
            f"Refusing to push {source} to {repo}: privacy findings in {', '.join(scan['flagged_files'])}.",
            code="refused",
            facts={"repo_id": repo, **scan},
        )
    if dry_run:
        return {
            **made,
            "allow_pii": bool(allow_pii),
            "card": card,
            "privacy_scan": scan,
            "url": f"https://huggingface.co/datasets/{repo}",
        }
    _needs_hub()
    api, repo, url = _open_hub_repo(repo, repo_type="dataset", private=private)
    to = {"repo_id": repo, "repo_type": "dataset"}
    if source.is_dir():
        api.upload_folder(
            **to,
            folder_path=source,
            commit_message="Upload dataset with actuator data push",
            ignore_patterns=["*.partial", "*/*.partial", "paired_all.jsonl", "*/paired_all.jsonl"],
        )
    else:
        api.upload_file(
            **to,
            path_or_fileobj=str(source),
            path_in_repo=source.name,
            commit_message="Upload dataset with actuator data push",
        )
    api.upload_file(
        **to,
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Dataset card generated by Actuator",
    )
    return {**made, "repo_id": repo, "url": url}


def _described(entry: Mapping[str, Any], hint: str | None) -> dict[str, Any]:
    tags = [str(t) for t in entry.get("tags") or ()]
    card = entry.get("cardData") or {}

    def tagged(key: str) -> str:
        prefix = f"{key}:"
        named = (t.removeprefix(prefix).strip() for t in tags if t.startswith(prefix))
        given = card.get(key)
        first = given[0] if isinstance(given, list) and given else given
        return next(filter(None, named), None) or str(first or "").strip() or "unknown"

    terms = tagged("license").lower()
    blob = " ".join((str(entry.get("id")), *tags, hint or "")).lower()
    fits = (label for words, label in _RECIPE_FITS if any(w in blob for w in words))
    return {
        "id": str(entry.get("id") or ""),
        "license": tagged("license"),
        "downloads": int(entry.get("downloads") or 0),
        "likes": int(entry.get("likes") or 0),
        "size_category": tagged("size_categories"),
        "gated": entry.get("gated") not in (None, False, "false", "False"),
        "commercial_ok": terms.startswith(_COMMERCIAL)
        and {"nc", "nd"}.isdisjoint(terms.split("-")),
        "recipe_fit": next(fits, "sft (conversational / qa)"),
    }


def search_hub_datasets(
    query: str, *, limit: int = 15, task_hint: str | None = None
) -> list[dict[str, Any]]:
    """The Hub's most downloaded datasets matching ``query``."""
    words = query.strip()
    if not words:
        raise ActuatorRefusal("search query must be non-empty")
    asked = {
        "search": words,
        "limit": max(1, min(int(limit), 100)),
        "sort": "downloads",
        "direction": "-1",
        "full": "true",
    }
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    try:
        from huggingface_hub import get_token

        token = get_token()
    except ImportError:
        token = os.environ.get("HF_TOKEN")
    request = urllib.request.Request(
        f"{host}/api/datasets?{urllib.parse.urlencode(asked)}", headers={"User-Agent": "actuator"}
    )
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            found = json.loads(answer.read())
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"Could not query Hub datasets for {words!r}: {exc}") from exc
    return [_described(entry, task_hint) for entry in found]
