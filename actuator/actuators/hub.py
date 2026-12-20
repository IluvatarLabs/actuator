"""``actuator push``: a trained model to the Hugging Face Hub, private unless asked otherwise,
with a model card written from its receipt.

The Hub's own client does the work: ``HfApi.create_repo``, ``upload_folder`` for the
model, and ``upload_file`` for the card. What is uploaded is the gated export, never
a run's working files: given a run directory, the model it kept (``quantize.kept_model``: its
``export-native``, or ``export-adapter``, the LoRA adapter kept alone); given that model, itself;
given any other directory (another export, an adapter), that directory as it is, but for a run's
log (``cli/launch.TRAINING_LOG``), which no upload holds. A model the run's gate held back goes
only with ``--export-anyway``. The card is TRL's shape (``ModelCardData`` with ``base_model``
unless the model was a local directory, ``library_name`` and ``tags``, PEFT's for an adapter;
TRL 1.14.2 ``trainer/base_trainer.py:156-160``,
``trainer/utils.py:352-359``) with the receipt's plain sentences as its text
(:func:`actuator.audit.narrate.render_receipt_plain`, what ``actuator explain --plain`` prints),
so a card says nothing the run's own record does not.
"""

from __future__ import annotations

import contextlib
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "HARNESS_ADAPTER_TAG",
    "push",
    "push_dataset_to_hub",
    "render_dataset_card",
    "search_hub_datasets",
]

HARNESS_ADAPTER_TAG = "harness-adapter"
_HARNESS_TRANSFORMS = frozenset({"harness_adapter", "harness_refine", "coopt"})
_HARNESS_STEP_KINDS = frozenset({"harness_adapter", "harness_refine", "coopt", "bundle"})
_HARNESS_ARTIFACT_KINDS = frozenset({"bundle", "harness_patch"})

_HELD = (
    "This run's gate blocked export: it held this model back, and the model was uploaded anyway "
    "(`actuator push --export-anyway`), by the choice of the person who uploaded it."
)
"""The sentence a held model's card carries, as an export of one carries its record
(``cli/artifact.BLOCKED_RECORD``)."""


def _is_bundle_dir(path: Path) -> bool:
    return (path / "bundle_manifest.json").is_file()


def _read_yaml_frontmatter_tags(readme_path: Path) -> list[str]:
    """Read YAML frontmatter ``tags`` from an existing README.md using pure stdlib."""
    if not readme_path.is_file():
        return []
    try:
        content = readme_path.read_text(encoding="utf-8")
    except OSError:
        return []
    if not content.startswith(("---\n", "---\r\n")):
        return []
    sep = "\r\n" if content.startswith("---\r\n") else "\n"
    parts = content.split(f"{sep}---", 1)
    if len(parts) != 2:
        return []
    header_body = parts[0].split(sep, 1)[1] if sep in parts[0] else ""
    lines = header_body.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("tags:"):
            continue
        rest = stripped[len("tags:") :].strip()
        if rest.startswith("[") and rest.endswith("]"):
            inner = rest[1:-1].strip()
            return [item.strip().strip("'\"") for item in inner.split(",") if item.strip()]
        if not rest:
            found: list[str] = []
            cursor = idx + 1
            while cursor < len(lines):
                cand = lines[cursor].strip()
                if cand.startswith("- "):
                    val = cand[2:].strip().strip("'\"")
                    if val:
                        found.append(val)
                    cursor += 1
                elif not cand:
                    cursor += 1
                else:
                    break
            return found
    return []


def _read_existing_readme_tags(*dirs: Path | None) -> list[str]:
    tags: list[str] = []
    for folder in dirs:
        if folder is None or not folder.is_dir():
            continue
        for candidate in (folder / "README.md", folder / "adapter" / "README.md"):
            for tag in _read_yaml_frontmatter_tags(candidate):
                if tag not in tags:
                    tags.append(tag)
    return tags


def _is_harness_artifact(document: Mapping[str, Any] | None, *dirs: Path | None) -> bool:
    """Return True when the receipt or directories describe a harness-trained adapter or bundle."""
    if isinstance(document, Mapping):
        if isinstance(document.get("harness_verdict"), Mapping) and document["harness_verdict"]:
            return True
        if str(document.get("artifact_kind") or "").strip() in _HARNESS_ARTIFACT_KINDS:
            return True
        run = document.get("run")
        if isinstance(run, Mapping):
            if str(run.get("transform") or "").strip() in _HARNESS_TRANSFORMS:
                return True
            if str(run.get("harness") or "").strip():
                return True
        exported = document.get("export")
        if isinstance(exported, Mapping):
            if str(exported.get("artifact_kind") or "").strip() in _HARNESS_ARTIFACT_KINDS:
                return True
            if str(exported.get("format") or "").strip() in _HARNESS_ARTIFACT_KINDS:
                return True
        steps = document.get("pipeline_steps")
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            for step in steps:
                if (
                    isinstance(step, Mapping)
                    and str(step.get("kind") or "").strip() in _HARNESS_STEP_KINDS
                ):
                    return True
    for folder in dirs:
        if folder is None or not folder.is_dir():
            continue
        if (
            _is_bundle_dir(folder)
            or _is_bundle_dir(folder / "bundle")
            or (folder / "harness_patch").is_dir()
        ):
            return True
        if HARNESS_ADAPTER_TAG in _read_existing_readme_tags(folder):
            return True
    return False


def _build_tags(
    *,
    adapter: bool,
    method: str,
    is_harness: bool,
    existing_tags: Sequence[str] = (),
) -> list[str]:
    tags: list[str] = ["actuator"]
    if adapter:
        tags.append("lora")
    if method:
        tags.append(method)
    if is_harness:
        tags.append(HARNESS_ADAPTER_TAG)
    for tag in existing_tags:
        if tag and tag not in tags:
            tags.append(tag)
    return list(dict.fromkeys(tags))


def _what(artifact_dir: Path, *, export_anyway: bool = False) -> tuple[Path, Path | None, bool]:
    """The folder to upload, the run whose receipt writes its card (``None``: no card), and
    whether its run's gate held it back. A run's model is found by the one rule export, chat and
    judging use (``quantize.kept_model``: given a run's folder, the model it kept; given that
    model, itself) and checked as ``actuator export`` checks it (``quantize.run_adapter``,
    ``quantize.run_export``): its bytes against the receipt, and a model the gate held back
    (or any other model inside a run whose gate blocked its export, ``quantize.held_back_by``)
    refused unless ``export_anyway`` (``--export-anyway``), the person's own choice."""
    from actuator.actuators.quantize import (
        held_back_by,
        kept_model,
        refuse_held,
        run_adapter,
        run_export,
    )
    from actuator.recipes.pipeline import SCORED_EXPORT

    candidate = artifact_dir
    if _is_bundle_dir(candidate):
        blocked_parent = held_back_by(candidate)
        held_bundle = blocked_parent is not None
        if held_bundle:
            assert blocked_parent is not None
            refuse_held(blocked_parent, candidate, export_anyway=export_anyway)
        if export_anyway and not held_bundle:
            raise ActuatorRefusal(
                f"--export-anyway uploads a model a run's gate held back, and {artifact_dir} is "
                f"not one. Leave out --export-anyway. Nothing was uploaded."
            )
        card_source: Path | None = (
            candidate
            if (candidate / "receipt.json").is_file()
            else (
                candidate.parent
                if (candidate.parent / "receipt.json").is_file()
                else candidate
            )
        )
        return candidate, card_source, held_bundle

    if (candidate / "receipt.json").is_file():
        found = kept_model(candidate)
        if found is None:
            bundle_sub = candidate / "bundle"
            if _is_bundle_dir(bundle_sub):
                blocked_parent = held_back_by(bundle_sub)
                held_bundle = blocked_parent is not None
                if held_bundle:
                    assert blocked_parent is not None
                    refuse_held(blocked_parent, bundle_sub, export_anyway=export_anyway)
                if export_anyway and not held_bundle:
                    raise ActuatorRefusal(
                        f"--export-anyway uploads a model a run's gate held back, and "
                        f"{artifact_dir} is not one. Leave out --export-anyway. Nothing was uploaded."
                    )
                return bundle_sub, candidate, held_bundle
            raise ActuatorRefusal(
                f"The run in {candidate} kept no model to upload (`actuator explain {candidate}` "
                f"says how it ended). Nothing was uploaded."
            )
        candidate = found[0]
    held: bool | None = None
    adapter = run_adapter(candidate, export_anyway=export_anyway)
    if adapter is not None:
        run, folder, held = adapter
    else:
        associated = run_export(candidate, export_anyway=export_anyway)
        if associated is not None:
            run, folder = associated
            held = folder.name == SCORED_EXPORT
        elif (blocked := held_back_by(candidate)) is not None:  # another model in such a run
            refuse_held(blocked, candidate, export_anyway=export_anyway)
            run, folder, held = blocked, candidate, True
    if export_anyway and not held:
        raise ActuatorRefusal(
            f"--export-anyway uploads a model a run's gate held back, and {artifact_dir} is not "
            f"one. Leave out --export-anyway. Nothing was uploaded."
        )
    if held is not None:
        return folder, run, held
    if not artifact_dir.is_dir() or not any(artifact_dir.iterdir()):
        raise ActuatorRefusal(
            f"{artifact_dir} is not a directory with a model in it. Give a run's directory, its "
            f"export-adapter or export-native, or a directory `actuator export` wrote. Nothing was "
            f"uploaded."
        )
    return artifact_dir, None, False


def _base_model_from_adapter_config(folder: Path) -> str | None:
    for cfg_path in (folder / "adapter_config.json", folder / "adapter" / "adapter_config.json"):
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(cfg, dict):
            raw = str(cfg.get("base_model_name_or_path") or "").strip()
            if raw and not Path(raw).expanduser().is_dir():
                return raw
    return None


def _card(
    run_dir: Path,
    repo_id: str,
    *,
    adapter: bool = False,
    held: bool = False,
    artifact_dir: Path | None = None,
) -> str:
    """The model card: TRL's metadata (PEFT's for a LoRA adapter, ``adapter``: ``library_name``
    ``peft`` and the ``lora`` tag, as PEFT's own card writes them; plus ``harness-adapter``
    whenever the run, receipt, or bundle is a harness-trained adapter or bundle, preserving
    existing tags) and the receipt's plain sentences, each a paragraph, with ``explain``'s warning
    first when the record does not verify, and, for a model its run's gate held back (uploaded
    with ``--export-anyway``), a sentence saying so (:data:`_HELD`). A harness-trained adapter's
    card also carries ``trained_reasoning`` (``{"effort", "thinking"}``, the reasoning setting it
    was trained at, nulls when not recorded) and says which setting to use it at."""
    from huggingface_hub import ModelCardData

    from actuator.audit import narrate
    from actuator.audit.receipt import read_receipt, verify_receipt
    from actuator.eval.harness_verdict import read_trained_reasoning
    from actuator.harness.contracts import normalize_reasoning, reasoning_advice
    from actuator.recipes.schema import hub_source

    existing_tags = _read_existing_readme_tags(artifact_dir, run_dir)
    receipt_dir = run_dir
    if not (receipt_dir / "receipt.json").is_file() and (
        receipt_dir / "against-1" / "receipt.json"
    ).is_file():
        receipt_dir = receipt_dir / "against-1"

    if not (receipt_dir / "receipt.json").is_file():
        if _is_bundle_dir(run_dir):
            has_adapter = adapter or (run_dir / "adapter" / "adapter_config.json").is_file()
            base = _base_model_from_adapter_config(run_dir)
            tags = _build_tags(
                adapter=has_adapter,
                method="",
                is_harness=True,
                existing_tags=existing_tags,
            )
            trained = normalize_reasoning(read_trained_reasoning(run_dir))
            data = ModelCardData(
                base_model=base,
                library_name="peft" if has_adapter else None,
                tags=tags,
                **({"trained_reasoning": trained} if has_adapter else {}),
            )
            sentences: list[str] = [*([_HELD] if held else [])]
            verdict_file = run_dir / "verdict.json"
            verdict_said = False
            if verdict_file.is_file():
                try:
                    verdict_doc = json.loads(verdict_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    verdict_doc = None
                if isinstance(verdict_doc, Mapping):
                    sentences.extend(narrate.plain_harness_verdict(verdict_doc))
                    verdict_said = "trained_reasoning" in verdict_doc
            advice = reasoning_advice(trained) if has_adapter and not verdict_said else None
            if advice:
                sentences.append(advice)
            if not sentences:
                sentences.append("Coupled harness delivery bundle verified with Actuator.")
            origin = (
                f"Built on [{base}](https://huggingface.co/{base}) with Actuator." if base else ""
            )
            body = "\n\n".join(part for part in (origin, *sentences) if part)
            return f"---\n{data.to_yaml()}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}\n"

        data = ModelCardData(
            library_name="peft" if adapter else "transformers",
            tags=["actuator", *(["lora"] if adapter else []), "convert"],
        )
        body = _HELD if held else "Converted with Actuator."
        return f"---\n{data.to_yaml()}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}\n"

    document = read_receipt(receipt_dir)
    _, problems = verify_receipt(receipt_dir, document)
    run = document.get("run") or {}
    raw_model = str(run.get("model") or "").strip()
    if raw_model and raw_model != "-":
        name, revision = hub_source(raw_model)
    else:
        name, revision = "", None
    base = None if not name or Path(name).expanduser().is_dir() else name  # TRL's rule
    method = str(run.get("transform") or "")
    has_bundle_adapter = bool(
        artifact_dir is not None and (artifact_dir / "adapter" / "adapter_config.json").is_file()
    )
    effective_adapter = adapter or has_bundle_adapter
    is_harness = _is_harness_artifact(document, run_dir, artifact_dir)
    is_weightless_patch = (
        not effective_adapter
        and (
            str(document.get("artifact_kind") or "") == "harness_patch"
            or (
                artifact_dir is not None
                and (
                    (artifact_dir / "patch_metadata.json").is_file()
                    or (artifact_dir / "patch.diff").is_file()
                    or (artifact_dir / "harness_patch").is_dir()
                )
                and not (artifact_dir / "config.json").is_file()
                and not (artifact_dir / "adapter_config.json").is_file()
            )
        )
    )
    tags = _build_tags(
        adapter=effective_adapter,
        method=method,
        is_harness=is_harness,
        existing_tags=existing_tags,
    )
    hv = document.get("harness_verdict")
    reasoning_said = "trained_reasoning" in document or (
        isinstance(hv, Mapping) and "trained_reasoning" in hv
    )
    trained: dict[str, Any] | None = None
    if is_harness and effective_adapter:
        raw_trained = document.get("trained_reasoning")
        if raw_trained is None and artifact_dir is not None:
            raw_trained = read_trained_reasoning(artifact_dir)
        if raw_trained is None and isinstance(hv, Mapping):
            raw_trained = hv.get("trained_reasoning")
        trained = normalize_reasoning(raw_trained)
    data = ModelCardData(
        base_model=base,
        library_name=(
            "peft" if effective_adapter else (None if is_weightless_patch else "transformers")
        ),
        tags=tags,
        **({"trained_reasoning": trained} if trained is not None else {}),
    )
    origin = (
        f"Trained from [{base}](https://huggingface.co/{base})"
        + (f" (revision `{revision}`)" if revision else "")
        + (f" by {method}" if method else "")
        + "."
        if base
        else ""
    )
    advice = reasoning_advice(trained) if trained is not None and not reasoning_said else None
    sentences = [
        *([narrate.PLAIN_UNVERIFIED] if problems else []),
        *([_HELD] if held else []),
        *narrate.render_receipt_plain(document),
        *([advice] if advice else []),
    ]
    body = "\n\n".join(part for part in (origin, *sentences) if part)
    return f"---\n{data.to_yaml()}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}\n"


def push(
    artifact_dir: str | Path, repo_id: str, *, private: bool = True, export_anyway: bool = False
) -> str:
    """Upload ``artifact_dir`` to the Hub repository ``repo_id`` (created when it does not exist,
    private unless ``private=False``), with a model card from the run's receipt when it has one.
    A model its run's gate held back is uploaded only with ``export_anyway`` (:func:`_what`).
    Returns the repository's address."""
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        from actuator.errors import install_command

        raise ActuatorRefusal(
            "Pushing models to the Hugging Face Hub requires huggingface_hub, which is not "
            f"installed. Install it with: pip install huggingface_hub (or {install_command('trl')})",
            code="addon_missing",
            facts={"package": "huggingface_hub"},
            remedies=(
                {"command": "pip install huggingface_hub"},
                {"command": install_command("trl")},
            ),
        ) from None

    from actuator.actuators.quantize import is_adapter

    folder, run, held = _what(Path(artifact_dir).expanduser(), export_anyway=export_anyway)
    has_adapter = is_adapter(folder) or (folder / "adapter" / "adapter_config.json").is_file()
    card = (
        _card(run, repo_id, adapter=has_adapter, held=held, artifact_dir=folder)
        if run is not None
        else None
    )
    api = HfApi()
    try:
        url = api.create_repo(repo_id, private=private, exist_ok=True)
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) not in (401, 403):
            raise
        raise ActuatorRefusal(
            f"The Hugging Face Hub would not let you create or write to {repo_id}: log in with a "
            f"token that can write (`hf auth login`), and check that you may write to the "
            f"account or organisation before the /. Nothing was uploaded."
        ) from exc
    repo = url.repo_id
    # create_repo(exist_ok=True) leaves an existing repository's visibility as it is: a public one
    # would publish what the default promises to keep private.
    if private and api.repo_info(repo).private is False:
        raise ActuatorRefusal(
            f"{repo} already exists on the Hub and is public, so pushing to it would publish this "
            f"model. Pass --public to publish it there, or choose another --repo. Nothing was "
            f"uploaded."
        )
    from actuator.cli.launch import TRAINING_LOG

    print(f"  uploading {folder} to {repo} ({'private' if private else 'public'})", flush=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=folder,
        commit_message="Upload with actuator push",
        # A run's log holds this computer's folders: never uploaded, at any depth (the client's
        # patterns match `*` across folders, huggingface_hub 1.32.0 utils/_paths.py:80-86).
        ignore_patterns=[TRAINING_LOG, f"*/{TRAINING_LOG}"],
    )
    if card is not None:
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo,
            commit_message="Model card from the run's receipt",
        )
    return str(url)


# ---------------------------------------------------------------------------
# Dataset cards, dataset Hub push, and Hub dataset search
# ---------------------------------------------------------------------------

_COMMERCIAL_LICENSES = frozenset(
    {
        "mit",
        "apache-2.0",
        "apache",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "wtfpl",
        "zlib",
        "mpl-2.0",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-2.0",
        "cc-by-1.0",
        "cc-by",
        "cc-by-sa-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa",
        "cc0-1.0",
        "cc0",
        "odc-by",
        "cdla-permissive-1.0",
        "cdla-permissive-2.0",
    }
)


def _is_commercial_license(license_name: str | None) -> bool:
    """Return True if ``license_name`` is a known permissive commercial-use license."""
    if not license_name:
        return False
    norm = license_name.strip().lower()
    if not norm or norm in ("unknown", "other", "proprietary", "none"):
        return False
    if "nc" in norm.split("-"):
        return False
    if norm in _COMMERCIAL_LICENSES:
        return True
    return norm.startswith(("mit-", "apache-", "bsd-", "cc-by-4", "cc-by-3", "cc0", "odc-by"))


def _size_bucket(row_count: int) -> str:
    if row_count < 1_000:
        return "n<1K"
    if row_count < 10_000:
        return "1K<n<10K"
    if row_count < 100_000:
        return "10K<n<100K"
    if row_count < 1_000_000:
        return "100K<n<1M"
    if row_count < 10_000_000:
        return "1M<n<10M"
    return "n>10M"


_EXCLUDED_DATASET_FILES = frozenset(
    {
        "readme.md",
        "manifest.json",
        "plan.json",
        "eval_plan.json",
        "generation.json",
        "split.json",
        "paired_all.jsonl",
    }
)
_EXCLUDED_DATASET_SUFFIXES = (".partial", ".filter.json", ".review.json")
_PRIMARY_EXT_PRIORITY = {
    ".jsonl": 0,
    ".parquet": 1,
    ".csv": 2,
    ".json": 3,
    ".txt": 4,
    ".md": 5,
}


def _is_dataset_data_file(path: Path, suffixes: Sequence[str]) -> bool:
    """Return True if ``path`` is a real dataset file (not card, metadata, or audit log)."""
    lower_name = path.name.lower()
    if lower_name in _EXCLUDED_DATASET_FILES:
        return False
    if any(lower_name.endswith(suffix) for suffix in _EXCLUDED_DATASET_SUFFIXES):
        return False
    return path.suffix.lower() in suffixes


def _inspect_dataset_path(path: str | Path) -> dict[str, Any]:
    """Validate a dataset file or dataset directory and summarize rows, shape, and files."""
    from actuator.data.rows import SUFFIXES, validate

    target = Path(path).expanduser()
    if not target.exists():
        raise ActuatorRefusal(f"{target}: dataset file or directory not found")

    if target.is_file():
        validated = validate(target)
        return {
            "path": target,
            "is_dir": False,
            "files": [target.name],
            "data_files": [target],
            "rows": len(validated.rows),
            "shape": validated.shape,
            "methods": list(validated.methods),
            "sha256": validated.sha256,
            "quality": dict(validated.quality),
            "validated": validated,
        }

    if target.is_dir():
        data_files = sorted(
            p
            for p in target.iterdir()
            if p.is_file() and _is_dataset_data_file(p, SUFFIXES)
        )
        if not data_files:
            raise ActuatorRefusal(
                f"{target}: directory holds no dataset files ({', '.join(SUFFIXES)})"
            )
        preferred_names = (
            "train.jsonl",
            "train_no_sysprompt.jsonl",
            "sft.jsonl",
            "generated.jsonl",
            "dpo.jsonl",
        )
        by_name = {p.name: p for p in data_files}
        primary = next((by_name[name] for name in preferred_names if name in by_name), None)
        if primary is None:
            primary = min(
                data_files,
                key=lambda p: (_PRIMARY_EXT_PRIORITY.get(p.suffix.lower(), 99), p.name),
            )
        validated = validate(primary)
        total_rows = len(validated.rows)
        for other in data_files:
            if other == primary:
                continue
            with contextlib.suppress(Exception):
                other_val = validate(other, check_quality=False)
                total_rows += len(other_val.rows)
        return {
            "path": target,
            "is_dir": True,
            "files": [p.name for p in data_files],
            "data_files": data_files,
            "rows": total_rows,
            "shape": validated.shape,
            "methods": list(validated.methods),
            "sha256": validated.sha256,
            "quality": dict(validated.quality),
            "validated": validated,
        }

    raise ActuatorRefusal(f"{target}: not a readable dataset file or directory")


def _validate_dataset_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or not all(p.strip() for p in parts):
        raise ActuatorRefusal(
            f"{repo_id!r}: Hugging Face dataset repo_id must be formatted as 'owner/dataset-name'"
        )
    return cleaned


def _render_dataset_card_from_info(
    info: Mapping[str, Any],
    *,
    clean_repo: str,
    license_id: str = "apache-2.0",
    quality: Mapping[str, Any] | None = None,
    source_info: Mapping[str, Any] | str | None = None,
) -> str:
    """Render a dataset card from an already-inspected dataset summary."""
    import yaml

    q = dict(quality) if quality is not None else dict(info.get("quality") or {})
    row_count = int(info["rows"])
    shape = str(info["shape"])
    methods = list(info["methods"])
    pretty_name = clean_repo.split("/", 1)[1]

    task_map = {
        "messages": ["text-generation", "conversational"],
        "prompt-completion": ["question-answering", "text-generation"],
        "preference": ["text-generation"],
        "unpaired-preference": ["text-generation"],
        "prompt-only": ["text-generation"],
        "text": ["text-generation"],
        "tasks": ["text-generation"],
    }
    frontmatter = {
        "pretty_name": pretty_name,
        "license": license_id,
        "size_categories": [_size_bucket(row_count)],
        "task_categories": task_map.get(shape, ["text-generation"]),
        "tags": ["actuator", shape, *methods],
    }
    yaml_block = yaml.safe_dump(frontmatter, sort_keys=False).strip()

    lines = [
        "---",
        yaml_block,
        "---",
        "",
        f"# {pretty_name}",
        "",
        "Dataset validated and packaged with [Actuator](https://github.com/IluvatarLabs/actuator).",
        "",
        "## Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Repository | `{clean_repo}` |",
        f"| Rows | {row_count} |",
        f"| Format | `{shape}` |",
        f"| Compatible methods | {', '.join(f'`{m}`' for m in methods)} |",
        f"| License | `{license_id}` |",
        f"| Source digest | `{info['sha256']}` |",
        "",
    ]

    if q:
        struct = q.get("structure") or {}
        pii = q.get("pii") or {}
        enc = q.get("encrypted_reasoning") or {}
        near = q.get("near_duplicates") or {}
        overlap = q.get("cross_split_overlap")
        lines.extend(
            [
                "## Quality Report",
                "",
                (
                    f"- **Structural issues:** {int(struct.get('issue_rows', 0))} affected row(s) "
                    f"out of {int(struct.get('total_rows', row_count))}"
                ),
                (
                    f"- **PII & secrets scan:** {int(pii.get('total_findings', 0))} finding(s) across "
                    f"{int(pii.get('affected_rows', 0))} row(s)"
                    + (" (scrubbed)" if pii.get("scrubbed") else "")
                ),
                (
                    f"- **Encrypted reasoning blocks:** "
                    f"{int(enc.get('total_blocks', pii.get('encrypted_reasoning_blocks', 0)))} block(s) "
                    f"across {int(enc.get('affected_rows', pii.get('rows_with_encrypted_reasoning', 0)))} row(s)"
                    + (" (stripped)" if enc.get("stripped") else "")
                ),
                (
                    f"- **Near-duplicates:** {int(near.get('duplicate_count', 0))} detected"
                    + (
                        f" (threshold {near.get('threshold')})"
                        if near.get("threshold") is not None
                        else ""
                    )
                    + (" (removed)" if near.get("applied") else "")
                ),
            ]
        )
        if isinstance(overlap, Mapping):
            lines.append(
                f"- **Cross-split overlap:** {int(overlap.get('exact_matches', 0))} exact match(es), "
                f"{int(overlap.get('ngram_overlap_count', 0))} n-gram overlap row(s)"
            )
        lines.append("")

    lines.append("## Provenance")
    lines.append("")
    if isinstance(source_info, Mapping):
        for key, value in source_info.items():
            lines.append(f"- **{key}:** {value}")
    elif isinstance(source_info, str) and source_info.strip():
        lines.append(source_info.strip())
    else:
        lines.append(f"- Prepared from `{info['path'].name}` with Actuator data validation.")
    lines.append("")
    return "\n".join(lines)


def render_dataset_card(
    path: str | Path,
    *,
    repo_id: str,
    license_id: str = "apache-2.0",
    quality: Mapping[str, Any] | None = None,
    source_info: Mapping[str, Any] | str | None = None,
) -> str:
    """Render a YAML-frontmatter Hugging Face dataset card (``README.md``) with quality and
    Actuator provenance. Never includes raw secret values."""
    clean_repo = _validate_dataset_repo_id(repo_id)
    info = _inspect_dataset_path(path)
    return _render_dataset_card_from_info(
        info,
        clean_repo=clean_repo,
        license_id=license_id,
        quality=quality,
        source_info=source_info,
    )


def _scan_dataset_upload_privacy(
    info: Mapping[str, Any],
    card_markdown: str,
) -> dict[str, Any]:
    """Scan all dataset files, companion metadata files, and rendered dataset card for
    PII/secrets and opaque encrypted reasoning blocks before any Hub upload."""
    from actuator.data.quality import (
        detect_encrypted_reasoning_blocks,
        scan_dataset_pii,
    )
    from actuator.data.rows import validate

    data_files: list[Path] = list(info.get("data_files") or [info["path"]])
    total_pii = 0
    rows_with_pii = 0
    pii_counts: dict[str, int] = {}
    total_reasoning_blocks = 0
    rows_with_reasoning = 0
    flagged_files: list[str] = []

    def _scan_records(label: str, records: Sequence[Mapping[str, Any]]) -> None:
        nonlocal total_pii, rows_with_pii, total_reasoning_blocks, rows_with_reasoning
        pii_res = scan_dataset_pii(records)
        file_pii = int(pii_res["total_findings"])
        file_reasoning = 0
        file_reasoning_rows = 0
        for rec in records:
            blocks = detect_encrypted_reasoning_blocks(rec)
            if blocks:
                file_reasoning += len(blocks)
                file_reasoning_rows += 1
        total_pii += file_pii
        rows_with_pii += int(pii_res["affected_rows"])
        for cat, cnt in pii_res["counts"].items():
            if cnt:
                pii_counts[cat] = pii_counts.get(cat, 0) + int(cnt)
        total_reasoning_blocks += file_reasoning
        rows_with_reasoning += file_reasoning_rows
        if file_pii or file_reasoning:
            flagged_files.append(label)

    for data_file in data_files:
        raw_records: list[Mapping[str, Any]] = []
        suffix = data_file.suffix.lower()
        if suffix == ".jsonl":
            from actuator.data.jsonl import iter_jsonl_lines

            for raw_line in iter_jsonl_lines(data_file.read_text(encoding="utf-8-sig")):
                line = raw_line.strip()
                try:
                    parsed = json.loads(line)
                except ValueError:
                    raw_records.append({"text": line})
                else:
                    raw_records.append(parsed if isinstance(parsed, Mapping) else {"value": parsed})
        elif suffix == ".json":
            try:
                parsed = json.loads(data_file.read_text(encoding="utf-8-sig"))
            except ValueError:
                raw_records = []
            else:
                if isinstance(parsed, list):
                    raw_records = [
                        item if isinstance(item, Mapping) else {"value": item} for item in parsed
                    ]
                elif isinstance(parsed, Mapping):
                    raw_records = [parsed]
        else:
            validated_file = validate(data_file, check_quality=False)
            raw_records = list(validated_file.rows)
        _scan_records(data_file.name, raw_records)

    target: Path = info["path"]
    if info.get("is_dir") and target.is_dir():
        for meta_name in ("split.json", "generation.json", "plan.json", "manifest.json", "eval_plan.json"):
            meta_path = target / meta_name
            if not meta_path.is_file():
                continue
            try:
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            _scan_records(meta_name, [meta_obj if isinstance(meta_obj, Mapping) else {"value": meta_obj}])

    _scan_records("README.md", [{"text": card_markdown}])

    return {
        "has_findings": bool(total_pii or total_reasoning_blocks),
        "total_pii_findings": total_pii,
        "rows_with_pii": rows_with_pii,
        "pii_counts": pii_counts,
        "encrypted_reasoning_blocks": total_reasoning_blocks,
        "rows_with_encrypted_reasoning": rows_with_reasoning,
        "flagged_files": flagged_files,
    }


def push_dataset_to_hub(
    path: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    license_id: str = "apache-2.0",
    token: str | None = None,
    dry_run: bool = False,
    allow_pii: bool = False,
    quality: Mapping[str, Any] | None = None,
    source_info: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Validate a dataset, render its Hugging Face dataset card, and push it to the Hub.

    Defaults to ``private=True`` and refuses to push to an already-public repository unless
    ``private=False`` is explicitly requested. Refuses upload loudly if PII/secrets or opaque
    encrypted reasoning blocks remain in any data file, companion metadata, or dataset card
    unless ``allow_pii=True`` is explicitly passed. When ``dry_run=True``, validates locally
    and renders the card without making any network requests.
    """
    clean_repo = _validate_dataset_repo_id(repo_id)
    info = _inspect_dataset_path(path)
    q = dict(quality) if quality is not None else dict(info.get("quality") or {})
    card = _render_dataset_card_from_info(
        info,
        clean_repo=clean_repo,
        license_id=license_id,
        quality=q,
        source_info=source_info,
    )

    privacy_scan = _scan_dataset_upload_privacy(info, card)
    if privacy_scan["has_findings"] and not allow_pii:
        details: list[str] = []
        if privacy_scan["total_pii_findings"]:
            cats = ", ".join(
                f"{k}={v}" for k, v in sorted(privacy_scan["pii_counts"].items())
            )
            details.append(
                f"{privacy_scan['total_pii_findings']} PII/secret finding(s) across "
                f"{privacy_scan['rows_with_pii']} row(s)"
                + (f" ({cats})" if cats else "")
            )
        if privacy_scan["encrypted_reasoning_blocks"]:
            details.append(
                f"{privacy_scan['encrypted_reasoning_blocks']} opaque encrypted reasoning block(s) "
                f"across {privacy_scan['rows_with_encrypted_reasoning']} row(s)"
            )
        first_data = (info.get("data_files") or [info["path"]])[0]
        raise ActuatorRefusal(
            f"Refusing to push {info['path']} to {clean_repo}: detected {'; '.join(details)} "
            f"in {', '.join(privacy_scan['flagged_files'])}. "
            f"Scrub first with: actuator data validate {first_data} --scrub-pii "
            f"--strip-reasoning-blobs --out <clean_file> "
            f"(or pass --allow-pii only if publishing intentionally). Nothing was uploaded.",
            code="refused",
            facts={
                "repo_id": clean_repo,
                "flagged_files": privacy_scan["flagged_files"],
                "total_pii_findings": privacy_scan["total_pii_findings"],
                "pii_counts": privacy_scan["pii_counts"],
                "encrypted_reasoning_blocks": privacy_scan["encrypted_reasoning_blocks"],
            },
        )

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": clean_repo,
            "repo_type": "dataset",
            "private": bool(private),
            "allow_pii": bool(allow_pii),
            "license": license_id,
            "rows": int(info["rows"]),
            "shape": str(info["shape"]),
            "methods": list(info["methods"]),
            "files": list(info["files"]),
            "card": card,
            "quality": q,
            "privacy_scan": privacy_scan,
            "url": f"https://huggingface.co/datasets/{clean_repo}",
        }

    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        from actuator.errors import install_command

        raise ActuatorRefusal(
            "Pushing datasets to the Hugging Face Hub requires huggingface_hub, which is not "
            f"installed. Install it with: pip install huggingface_hub (or {install_command('trl')})",
            code="addon_missing",
            facts={"package": "huggingface_hub"},
            remedies=(
                {"command": "pip install huggingface_hub"},
                {"command": install_command("trl")},
            ),
        ) from None

    api = HfApi(token=token)
    try:
        url = api.create_repo(clean_repo, repo_type="dataset", private=private, exist_ok=True)
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) not in (401, 403):
            raise
        raise ActuatorRefusal(
            f"The Hugging Face Hub would not let you create or write to dataset {clean_repo}: "
            f"log in with a write token (`hf auth login`) and check permissions for the account "
            f"before '/'. Nothing was uploaded."
        ) from exc

    repo = url.repo_id
    if private and api.repo_info(repo, repo_type="dataset").private is False:
        raise ActuatorRefusal(
            f"{repo} already exists on the Hub and is public, so pushing to it would publish "
            f"this dataset. Pass --public to publish it there, or choose another repo_id. "
            f"Nothing was uploaded."
        )

    target: Path = info["path"]
    if info["is_dir"]:
        api.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=target,
            commit_message="Upload dataset with actuator data push",
            ignore_patterns=[
                "*.partial",
                "*/*.partial",
                "paired_all.jsonl",
                "*/paired_all.jsonl",
            ],
        )
    else:
        api.upload_file(
            path_or_fileobj=str(target),
            path_in_repo=target.name,
            repo_id=repo,
            repo_type="dataset",
            commit_message="Upload dataset with actuator data push",
        )

    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message="Dataset card generated by Actuator",
    )

    return {
        "dry_run": False,
        "repo_id": repo,
        "repo_type": "dataset",
        "private": bool(private),
        "license": license_id,
        "rows": int(info["rows"]),
        "shape": str(info["shape"]),
        "methods": list(info["methods"]),
        "files": list(info["files"]),
        "quality": q,
        "url": str(url),
    }


def _extract_tag_value(tags: Sequence[str], prefix: str) -> str | None:
    for tag in tags:
        if isinstance(tag, str) and tag.startswith(prefix):
            val = tag[len(prefix) :].strip()
            if val:
                return val
    return None


def _infer_recipe_fit(
    dataset_id: str,
    tags: Sequence[str],
    *,
    task_hint: str | None = None,
) -> str:
    lower_id = dataset_id.lower()
    lower_tags = " ".join(str(t).lower() for t in tags)
    blob = f"{lower_id} {lower_tags} {(task_hint or '').lower()}"

    if any(k in blob for k in ("dpo", "orpo", "kto", "preference", "rlhf", "ultrafeedback", "helpsteer")):
        return "dpo / orpo / kto (preference)"
    if any(k in blob for k in ("vision", "vqa", "image", "multimodal", "llava", "ocr")):
        return "sft (vision)"
    if any(k in blob for k in ("gsm8k", "math", "code", "humaneval", "mbpp", "reasoning", "rlvr", "grpo")):
        return "grpo / sft (verifiable rl)"
    if any(k in blob for k in ("safety", "guard", "refusal", "xstest", "harm")):
        return "safety eval / circuit-breaker"
    if any(k in blob for k in ("bio", "med", "pubmed", "chem", "science", "genom")):
        return "sft / grpo (science)"
    return "sft (conversational / qa)"


def _format_hub_dataset_entry(
    *,
    dataset_id: str,
    tags: Sequence[str],
    downloads: int,
    likes: int,
    gated: Any,
    card_data: Mapping[str, Any] | None = None,
    task_hint: str | None = None,
) -> dict[str, Any]:
    license_val = _extract_tag_value(tags, "license:")
    if not license_val and isinstance(card_data, Mapping):
        raw_lic = card_data.get("license")
        if isinstance(raw_lic, list) and raw_lic:
            license_val = str(raw_lic[0])
        elif isinstance(raw_lic, str) and raw_lic.strip():
            license_val = raw_lic.strip()
    license_str = license_val or "unknown"

    size_val = _extract_tag_value(tags, "size_categories:")
    if not size_val and isinstance(card_data, Mapping):
        raw_sz = card_data.get("size_categories")
        if isinstance(raw_sz, list) and raw_sz:
            size_val = str(raw_sz[0])
        elif isinstance(raw_sz, str) and raw_sz.strip():
            size_val = raw_sz.strip()
    size_str = size_val or "unknown"

    is_gated = bool(gated) if gated not in (None, False, "false", "False") else False
    return {
        "id": dataset_id,
        "license": license_str,
        "downloads": int(downloads or 0),
        "likes": int(likes or 0),
        "size_category": size_str,
        "gated": is_gated,
        "commercial_ok": _is_commercial_license(license_str),
        "recipe_fit": _infer_recipe_fit(dataset_id, tags, task_hint=task_hint),
    }


def search_hub_datasets(
    query: str,
    *,
    limit: int = 15,
    task_hint: str | None = None,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Search the Hugging Face Hub for datasets, reporting license, commercial suitability,
    size bucket, gating, popularity, and Actuator recipe fit."""
    cleaned = query.strip()
    if not cleaned:
        raise ActuatorRefusal("search query must be a non-empty string")
    bounded = max(1, min(int(limit), 100))

    try:
        from huggingface_hub import HfApi

        api = HfApi()
        items = list(
            api.list_datasets(
                search=cleaned,
                limit=bounded,
                sort="downloads",
                direction=-1,
                full=True,
            )
        )
        results: list[dict[str, Any]] = []
        for item in items:
            card_raw = getattr(item, "card_data", None) or getattr(item, "cardData", None)
            card_dict = (
                card_raw.to_dict()
                if hasattr(card_raw, "to_dict")
                else (dict(card_raw) if isinstance(card_raw, Mapping) else None)
            )
            results.append(
                _format_hub_dataset_entry(
                    dataset_id=str(getattr(item, "id", "")),
                    tags=list(getattr(item, "tags", None) or ()),
                    downloads=int(getattr(item, "downloads", 0) or 0),
                    likes=int(getattr(item, "likes", 0) or 0),
                    gated=getattr(item, "gated", False),
                    card_data=card_dict,
                    task_hint=task_hint,
                )
            )
        return results
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001 - fall back to stdlib HTTP query cleanly
        fallback_err = exc
    else:
        fallback_err = None

    params = urllib.parse.urlencode(
        {
            "search": cleaned,
            "limit": str(bounded),
            "sort": "downloads",
            "direction": "-1",
            "full": "true",
        }
    )
    url = f"https://huggingface.co/api/datasets?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ActuatorHubSearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        detail = fallback_err or exc
        raise ActuatorRefusal(
            f"Could not query Hugging Face Hub datasets for {cleaned!r}: {detail}"
        ) from None

    if not isinstance(payload, list):
        return []
    return [
        _format_hub_dataset_entry(
            dataset_id=str(entry.get("id", "")),
            tags=list(entry.get("tags") or ()),
            downloads=int(entry.get("downloads", 0) or 0),
            likes=int(entry.get("likes", 0) or 0),
            gated=entry.get("gated", False),
            card_data=entry.get("cardData") if isinstance(entry.get("cardData"), Mapping) else None,
            task_hint=task_hint,
        )
        for entry in payload
        if isinstance(entry, Mapping) and entry.get("id")
    ]
