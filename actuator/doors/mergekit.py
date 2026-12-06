"""Model merging through mergekit, imported unmodified from the ``[merge]`` extra.

Two entries, both on mergekit 0.1.5's own API, ``MergeConfiguration`` and ``run_merge``
(``mergekit/config.py:106-120``, ``mergekit/merge.py:30-35``), as TRL 1.14.2 reaches it
(``trl/experimental/merge_model_callback.py:26-28``):

- :func:`merge` runs the user's mergekit YAML unchanged, parsed exactly as ``mergekit-yaml``
  parses it (``yaml.safe_load``, then ``MergeConfiguration.model_validate``,
  ``mergekit/scripts/run_yaml.py:24-35``), for ``actuator merge``;
- :func:`merge_onto` blends a trained model back toward the model it was trained from, for the
  recipe's ``transform.merge_back`` (TRL's ``MergeModelCallback`` serves the same purpose,
  ``merge_model_callback.py:48-112``).

Both run with :data:`OPTIONS`; every other mergekit option keeps mergekit's default.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

__all__ = ["DENSITY", "METHODS", "OPTIONS", "merge", "merge_onto"]

METHODS = ("linear", "slerp", "ties", "dare_ties")
"""``transform.merge_back.method``: the four TRL's ``MergeConfig`` offers (``:56-62``)."""

DENSITY = [1.0, 0.7, 0.1]
"""The share of the trained model's change that ``ties`` and ``dare_ties`` keep, a gradient
from the first layer to the last: TRL's ``MergeConfig`` gives it to the trained model
(``merge_model_callback.py:96,104``), from mergekit's own TIES example (``examples/ties.yml:4``
at v0.1.5). At a density of 1 both methods keep the whole change, and so equal ``linear``."""

OPTIONS: dict[str, Any] = {"device": "auto", "random_seed": 0}
"""mergekit's options for both entries. ``device="auto"`` merges on a CUDA GPU when there is
one, else on the CPU, as TRL's ``merge_models`` asks (``merge_model_callback.py:284-290``;
mergekit resolves it, ``mergekit/options.py:81-88``). ``random_seed=0``: ``dare_ties`` drops a
random part of each change, and a run's seed is 0 unless set (``run.seed``), so the same inputs
give the same merge (``mergekit/merge.py:36-37``)."""


def _mergekit() -> tuple[Any, Any, Any]:
    """mergekit's three names, or the refusal naming the extra that installs them."""
    try:
        from mergekit.config import MergeConfiguration
        from mergekit.merge import MergeOptions, run_merge
    except ModuleNotFoundError as exc:
        command = install_command("merge")
        raise ActuatorRefusal(
            f"Merging needs mergekit, which is not installed here ({exc.name} is missing): "
            f"install Model Merging from the app, or run {command}. Nothing was run.",
            code="addon_missing",
            facts={"addon": "merge"},
            remedies=({"addon": "merge"}, {"command": command}),
        ) from exc
    return MergeConfiguration, MergeOptions, run_merge


def _reference(model: str | Path) -> dict[str, Any]:
    """A model as mergekit's ``ModelReference`` holds it: a local directory, or a Hub id with the
    revision ``owner/repo@revision`` pins, split by the recipe tier's one rule (``hub_source``).
    The structured form, as TRL writes it (``merge_model_callback.py:143-147``), so a ``+`` or
    ``@`` in a directory's name is never read as an adapter or a revision
    (``mergekit/common.py:61-76``, ``:192-201``). A local directory is written absolute: mergekit's
    model card asks the Hub about a relative path with at most one ``/`` that exists here
    (``mergekit/card.py:62-76``, ``huggingface_hub.repo_exists``), which offline mode refuses."""
    from actuator.recipes.schema import hub_source

    path, revision = hub_source(str(model))
    local = Path(path).expanduser()
    if revision is None and local.exists():  # hub_source's local branch: the path as given
        path = str(local.resolve())
    return {"model": {"path": path, "revision": revision}}


def merge_onto(
    original_dir: str | Path,
    trained_dir: str | Path,
    out_dir: str | Path,
    *,
    method: str,
    weight: float,
    trained_tokenizer: bool = False,
) -> Path:
    """Blend the trained model back toward the original into ``out_dir``, and return it.

    ``weight`` is the trained model's share, from 0 (the original) to 1 (the trained model):

    - ``linear``: ``weight`` x trained + (1 - ``weight``) x original;
    - ``slerp``: the spherical interpolation at ``t = weight`` from the original (``t=0`` yields
      the base model, mergekit's ``docs/merge_methods.md:71``);
    - ``ties`` and ``dare_ties``: the original plus ``weight`` x the trained model's change from
      it, thinned to :data:`DENSITY` (TIES by magnitude with sign election; DARE at random,
      rescaled). Normalization is off: with one changed model it divides the weight back out
      (``mergekit/merge_methods/generalized_task_arithmetic.py:134,141``).

    The original is the base model for every method, so its config is the one written
    (``mergekit/merge.py:287-300``), and the weights take its dtype: no ``dtype`` is set, where
    TRL's ``MergeConfig`` sets float16 (``:93``), which bfloat16 weights can overflow.

    The tokenizer written is the original's, mergekit's default (copied from the base model,
    ``mergekit/merge.py:120-123``, ``:206-218``, ``:241-274``), unless ``trained_tokenizer``:
    then it is the trained model's, through mergekit's own ``tokenizer`` setting with the trained
    model as its ``source`` (``mergekit/config.py:117``, ``mergekit/tokenizer/config.py:37-40``;
    the form mergekit's README recommends over the older ``tokenizer_source``). The caller sets
    it whenever the recipe set ``training.chat_template``. TRL's ``clone_chat_template`` then
    changed the trained model's tokenizer: it replaced the template, added the source's tokens,
    and resized the embeddings to a multiple of 64, padding the tokenizer to match
    (``trl/chat_template_utils.py:95-132``, 1.14.2). Two vocabulary sizes stop a merge without
    it (``mergekit/merge_methods/base.py:291-303``). With it, mergekit aligns both models'
    embeddings to the trained vocabulary; a token only the trained model has takes the trained
    model's embedding (``mergekit/tokenizer/embed.py:133-138``). mergekit then writes that
    tokenizer, its template included, and sets the config's vocabulary size to it
    (``mergekit/merge.py:88-94``, ``:116-119``). It is not set otherwise. The two tokenizers
    then match, and taking the trained one would cut a padded embedding (Qwen's) to the
    tokenizer's length (``mergekit/tokenizer/embed.py:46-51``). With the trained tokenizer, the
    blend also takes the trained model's generation settings (:func:`_generation_settings`)."""
    MergeConfiguration, MergeOptions, run_merge = _mergekit()
    original, trained = _reference(original_dir), _reference(trained_dir)
    parameters: dict[str, Any] | None = None
    if method == "linear":
        models = [
            {"model": original, "parameters": {"weight": 1.0 - weight}},
            {"model": trained, "parameters": {"weight": weight}},
        ]
    elif method == "slerp":
        models = [{"model": original}, {"model": trained}]
        parameters = {"t": weight}
    else:  # ties, dare_ties
        models = [
            {"model": original},
            {"model": trained, "parameters": {"weight": weight, "density": DENSITY}},
        ]
        parameters = {"normalize": False}
    config = MergeConfiguration.model_validate(
        {
            "merge_method": method,
            "base_model": original,
            "models": models,
            "parameters": parameters,
            "tokenizer": {"source": trained} if trained_tokenizer else None,
        }
    )
    run_merge(config, str(out_dir), options=MergeOptions(**OPTIONS))
    # mergekit keeps each model's last shard open in its loader cache after the merge and never
    # flushes it (mergekit/io/tasks.py:20-50); flush_all drops those handles
    # (io/lazy_tensor_loader.py:150-153), so the caller can delete the trained model's folder
    # on a network filesystem, which lists an open file until its last handle closes.
    from mergekit.io.tasks import LoaderCache

    LoaderCache().flush_all()
    if trained_tokenizer:
        _generation_settings(Path(trained_dir), Path(out_dir))
    return Path(out_dir)


def _generation_settings(trained: Path, blend: Path) -> None:
    """The trained model's special-token ids and generation config, given to the blend, the rule
    ``methods.merge_onto_base`` follows for a merged adapter (its special tokens and generation config).
    mergekit wrote the original's ``config.json`` and, having taken the trained tokenizer, no
    ``generation_config.json`` (``mergekit/merge.py:48``, ``:97``, ``:116-123``). TRL's
    ``clone_chat_template`` set the template's end-of-sequence token on the trained model's
    config and generation config (``trl/chat_template_utils.py:104-107``, 1.14.2); without them,
    transformers generates from the blend's ``config.json`` and stops at the original's token
    (transformers 5.15.1 ``generation/utils.py:420-442``)."""
    trained_config = json.loads((trained / "config.json").read_text(encoding="utf-8"))
    path = blend / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if name in trained_config:
            config[name] = trained_config[name]
    # transformers' own layout for config.json (configuration_utils.py:1144)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    generation = trained / "generation_config.json"
    if generation.is_file():  # a model that cannot generate saves none (modeling_utils.py:3407)
        shutil.copyfile(generation, blend / "generation_config.json")


def merge(config_file: Path, out_dir: Path) -> list[str]:
    """Merge as ``config_file`` says into ``out_dir``, and return the models it merged, each
    as mergekit writes it (a path, or ``owner/repo@revision``), sorted.

    The file is read as ``mergekit-yaml`` reads it and passed on as written, so mergekit's model
    card in ``out_dir`` (``README.md``, ``mergekit_config.yml``) holds it unchanged
    (``mergekit/merge.py:99-114``). A file mergekit cannot read, and a merge mergekit stops, are
    refused with mergekit's own reason: the configuration and the models are the user's."""
    import yaml

    MergeConfiguration, MergeOptions, run_merge = _mergekit()
    source = config_file.read_text(encoding="utf-8")
    try:
        config = MergeConfiguration.model_validate(yaml.safe_load(source))
    except (yaml.YAMLError, ValueError, RuntimeError) as exc:
        # pydantic's ValidationError is a ValueError; mergekit's own validators raise
        # RuntimeError (mergekit/config.py:144-164).
        raise ActuatorRefusal(
            f"{config_file} is not a configuration mergekit can read: {exc}. mergekit's "
            f"configuration format is at https://github.com/arcee-ai/mergekit. Nothing was merged."
        ) from exc
    inputs = sorted({str(model) for model in config.referenced_models()})
    print(f"  merging {len(inputs)} models with mergekit into {out_dir}", flush=True)
    try:
        run_merge(config, str(out_dir), options=MergeOptions(**OPTIONS), config_source=source)
    except (ValueError, RuntimeError) as exc:
        # mergekit's checks of a configuration against its models (a method that needs a base
        # model, an adapter input without a cache, a chat template it cannot find) raise these;
        # Hub, network and disk failures pass on to the CLI's own plain sentences.
        raise ActuatorRefusal(
            f"mergekit stopped: {exc} (its output is above). Nothing usable was merged; fix "
            f"what it names, in {config_file} or its models, and run again into a new --out."
        ) from exc
    return inputs
