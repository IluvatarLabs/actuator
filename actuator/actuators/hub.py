"""``actuator push``: a trained model to the Hugging Face Hub, private unless asked otherwise,
with a model card written from its receipt.

The Hub's own client does the work, as Unsloth's, Axolotl's and TRL's pushes do it:
``HfApi.create_repo``, ``upload_folder`` for the model and ``upload_file`` for the card
(huggingface_hub 1.32.0 ``hf_api.py:4650,5876,5689``). What is uploaded is the gated export, never
a run's working files: given a run directory, its ``export-native``; given a run's
``export-native``, that; given any other directory (another export, an adapter), that directory
as it is, but for a run's log (``cli/launch.TRAINING_LOG``), which no upload holds. The card is
TRL's shape (``ModelCardData`` with ``base_model`` unless the model was a
local directory, ``library_name`` and ``tags``; TRL 1.14.2 ``trainer/base_trainer.py:156-160``,
``trainer/utils.py:352-359``) with the receipt's plain sentences as its text
(:func:`actuator.audit.narrate.render_receipt_plain`, what ``actuator explain --plain`` prints),
so a card says nothing the run's own record does not.
"""

from __future__ import annotations

from pathlib import Path

from actuator.errors import ActuatorRefusal

__all__ = ["push"]


def _what(artifact_dir: Path, *, export_anyway: bool = False) -> tuple[Path, Path | None, bool]:
    """The folder to upload, the run whose receipt writes its card (``None``: no card), and
    whether the upload overrides a blocked ship-gate."""
    from actuator.actuators.quantize import is_blocked_export, run_export

    associated = run_export(artifact_dir, export_anyway=export_anyway)
    if associated is not None:
        run, folder = associated
        blocked = is_blocked_export(run, folder)
        if export_anyway and not blocked:
            raise ActuatorRefusal(
                f"--export-anyway pushes a model a run's gate blocked (that run's "
                f"export-native.scoring or adapter), and {artifact_dir} is not one. Leave out "
                f"--export-anyway. Nothing was uploaded."
            )
        return folder, run, blocked
    if export_anyway:
        raise ActuatorRefusal(
            f"--export-anyway pushes a model a run's gate blocked, and {artifact_dir} is not a "
            f"recognized run artifact. Leave out --export-anyway. Nothing was uploaded."
        )
    if not artifact_dir.is_dir() or not any(artifact_dir.iterdir()):
        raise ActuatorRefusal(
            f"{artifact_dir} is not a directory with a model in it. Give a run's directory, its "
            f"export-adapter or export-native, or a directory `actuator export` wrote. Nothing was "
            f"uploaded."
        )
    return artifact_dir, None, False


def _card(
    run_dir: Path, repo_id: str, *, adapter: bool = False, blocked: bool = False
) -> str:
    """The model card: TRL/PEFT metadata and the receipt's plain sentences, each a paragraph, with
    ``explain``'s warning first when the record does not verify."""
    from huggingface_hub import ModelCardData

    from actuator.audit import narrate
    from actuator.audit.receipt import read_receipt, verify_receipt
    from actuator.recipes.schema import hub_source

    document = read_receipt(run_dir)
    _, problems = verify_receipt(run_dir, document)
    run = document.get("run") or {}
    name, revision = hub_source(str(run.get("model", "")))
    base = None if not name or Path(name).expanduser().is_dir() else name  # TRL's rule
    method = str(run.get("transform") or "")
    tags = ["actuator", *(["lora"] if adapter else []), *([method] if method else [])]
    data = ModelCardData(
        base_model=base,
        library_name="peft" if adapter else "transformers",
        tags=tags,
    )
    origin = (
        f"Trained from [{base}](https://huggingface.co/{base})"
        + (f" (revision `{revision}`)" if revision else "")
        + (f" by {method}" if method else "")
        + "."
        if base
        else ""
    )
    blocked_note = (
        "Note: this run's ship-gate blocked export; this model was uploaded explicitly with "
        "`actuator push --export-anyway`."
        if blocked
        else ""
    )
    sentences = [
        *([narrate.PLAIN_UNVERIFIED] if problems else []),
        *([blocked_note] if blocked_note else []),
        *narrate.render_receipt_plain(document),
    ]
    body = "\n\n".join(part for part in (origin, *sentences) if part)
    return f"---\n{data.to_yaml()}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}\n"


def push(
    artifact_dir: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    export_anyway: bool = False,
) -> str:
    """Upload ``artifact_dir`` to the Hub repository ``repo_id`` (created when it does not exist,
    private unless ``private=False``), with a model card from the run's receipt when it has one.
    Returns the repository's address."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    from actuator.actuators.quantize import is_adapter_dir

    folder, run, blocked = _what(Path(artifact_dir), export_anyway=export_anyway)
    card = (
        _card(run, repo_id, adapter=is_adapter_dir(folder), blocked=blocked)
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
