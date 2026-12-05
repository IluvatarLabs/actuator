"""``actuator chat``: talk to a trained model, one reply per turn; with ``--compare``, the same
message goes to a second model and both replies are shown, the original model by default
(Unsloth Studio's compare view, in the terminal).

In the registration shape ``COMMAND``/``HELP``/``add_arguments``/``run``, which
``actuator/cli/_main.py`` registers. A loop over ``adapters/inference/chat.load_chat``
(transformers' text-generation pipeline over the model's exact files), not a serving engine; each
model keeps its own side of the conversation, as a compare view's two panes do. torch and
transformers are imported inside :func:`run` (the adapter module loads no ML stack at import),
so this module imports on the base install.

``--image FILE`` shows a model trained on images a picture with the first message, as
llama.cpp's multimodal command takes one (``llama-mtmd-cli ... --image your_image.jpg``,
b11669 ``docs/multimodal/gemma3.md:50``); the adapter decides which models can see it
(``chat_images``) and opens it (``image_part``), both before any model loads.

A reply is generated as the model was trained unless a flag says otherwise: with its own
generation config (``--temperature``, ``--max-tokens``) and the thinking setting its run trained
with, else its chat template's own (``--thinking``, ``--no-thinking``), as Unsloth Studio's chat
pre-sets a model's own settings and offers a Thinking toggle (unsloth.ai/docs/new/studio/chat).
Under ``--compare`` the replies are greedy unless ``--temperature`` is given, so the two differ
only by the model, and both models are given the one thinking setting, as the verdict judges
both in the framing the run trained in.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any, TextIO

from actuator.adapters.inference.chat import (
    MAX_NEW_TOKENS_FLOOR,
    chosen_thinking,
    image_part,
    require_settings,
)
from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "chat"
HELP = (
    "talk to a trained model, one reply per turn; --compare also asks the model it started from, "
    "--image shows it a picture (--json: one turn, for scripts)"
)

ORIGINAL = "original"
"""``--compare`` given alone: the model the run started from, as the run's verdict loaded it,
read from the run's receipt (:func:`_original`)."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help="a model or run directory: a run folder, its export-adapter or export-native, or any saved model/adapter",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            'one turn: {"messages": [...]} on stdin, {"message": {...}} on stdout; with '
            '--compare, also {"compared": {"model": ..., "message": {...}}}, the compared model '
            'answering "compared_messages", its own history, when stdin carries one'
        ),
    )
    parser.add_argument(
        "--compare",
        nargs="?",
        const=ORIGINAL,
        default=None,
        metavar="MODEL",
        help=(
            "put each message to a second model too and show both replies: MODEL is "
            "owner/repo@revision or a model directory; given alone (after the model directory), "
            "the model the run started from, read from its receipt"
        ),
    )
    parser.add_argument(
        "--image",
        default=None,
        metavar="FILE",
        help=(
            "a picture (a .jpg or a .png, say) to show the model with your first message (with "
            "--json, with the last message); only a model trained on examples with images can "
            "see one"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "0 always gives the model's most likely reply; above 0, for example 0.7, replies are "
            "sampled and vary more (default: the model's own settings; 0 with --compare, so the "
            "two replies differ only by the model)"
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"the longest reply, in tokens (default: the model's own, at least "
            f"{MAX_NEW_TOKENS_FLOOR} where its context has room)"
        ),
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "turn a reasoning model's thinking on, or off with --no-thinking, where its chat "
            "template has the switch; with --compare, both models where each has it (default: "
            "as its run trained it, else the chat template's own)"
        ),
    )


def run(args: argparse.Namespace) -> int:
    """One reply per turn. ``--json``: one turn, ``{"messages": [...]}`` on stdin and
    ``{"message": {"role": "assistant", "content": ...}}`` on stdout (the answer shape of
    Ollama's ``/api/chat``), with ``compared`` beside it under ``--compare``, both models
    answering the same messages, or the compared model its own history when stdin also carries
    ``compared_messages``; otherwise a conversation in the terminal until an empty line or
    the end of input.

    Under ``--json`` stdout holds that object alone, since a script parses it whole (the job
    server's compare turn): what the libraries print while the models load and answer goes to
    stderr, as ``train --dry-run --json`` sends it, so a bare print of theirs (transformers
    5.15.1 ``utils/auto_docstring.py:3958``, its docstring check as a processor's class is
    defined) cannot come before the object."""
    if not args.json:
        return _chat(args, sys.stdout)
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        return _chat(args, stdout)


def _chat(args: argparse.Namespace, stdout: TextIO) -> int:
    """:func:`run`'s turns, with ``stdout`` the stream the ``--json`` object is printed on."""
    require_settings(args.temperature, args.max_tokens, args.thinking)  # first, before any load
    model = _model_dir(args.artifact)
    other, inputs = _original(model) if args.compare == ORIGINAL else (args.compare, {})
    beside = None if other is None else _where(other)
    # The chat's own model loads as what it is: for images exactly when its folder holds the
    # processor a run on rows with images saves. The model beside it loads as a text model, as
    # it always has, unless this chat shows a picture; then both must be able to see it.
    images = _images(str(model), None, args.image)
    beside_images = (
        beside is not None and args.image is not None and _images(*beside, args.image, inputs)
    )
    # A missing file, or one that is not a picture, is refused here, before any model loads.
    picture = None if args.image is None else image_part(args.image)
    settings = {
        # --compare: greedy unless a temperature is given, so the two replies differ only by
        # the model; otherwise the model's own sampling unless one is given.
        "temperature": 0.0 if other is not None and args.temperature is None else args.temperature,
        "max_tokens": args.max_tokens,
        # Asked of the chat's own model, whose run it is; the model beside it is given the same.
        "thinking": _thinking(model, args.thinking),
    }
    own_inputs = _run_inputs(model)
    shared_pair = (
        _shared_adapter_compare(model, beside, images, beside_images, settings, own_inputs, inputs)
        if beside is not None
        else None
    )
    if shared_pair is not None:
        answer, compare = shared_pair
    else:
        answer = _load(str(model), None, images, settings, own_inputs)
        compare = None if beside is None else _load(*beside, beside_images, settings, inputs)
    if args.json:
        given = json.load(sys.stdin)
        messages = given["messages"]
        # The compared model's own history, as the terminal's compare keeps one per model;
        # absent, it answers `messages` too.
        theirs = given.get("compared_messages")
        if picture is not None:
            messages[-1] = _shown(messages[-1], picture)
            if theirs is not None:
                theirs[-1] = _shown(theirs[-1], picture)
        out: dict[str, Any] = {"message": answer(messages)}
        if compare is not None:
            history = messages if theirs is None else theirs
            out["compared"] = {"model": other, "message": compare(history)}
        print(json.dumps(out), file=stdout)
        return 0
    with_other = f", and {other} beside it" if other is not None else ""
    showing = f"; your first message shows {args.image}" if picture is not None else ""
    print(f"chatting with {model}{with_other}{showing} (an empty line ends the conversation)")
    mine: list[dict[str, Any]] = []
    theirs: list[dict[str, Any]] = []
    label = "original" if args.compare == ORIGINAL else "compared"
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            return 0
        turn: dict[str, Any] = {"role": "user", "content": text}
        if picture is not None:  # the first message only; it stays in the conversation
            turn, picture = _shown(turn, picture), None
        mine.append(turn)
        mine.append(answer(mine))
        print(f"model> {mine[-1]['content']}")
        if getattr(answer, "last_truncated", None):
            print(
                f"  [reply reached --max-tokens {answer.last_truncated} limit; "
                f"pass --max-tokens N for longer replies]"
            )
        if compare is not None:
            theirs.append(turn)
            theirs.append(compare(theirs))
            print(f"{label}> {theirs[-1]['content']}")
            if getattr(compare, "last_truncated", None):
                print(
                    f"  [reply reached --max-tokens {compare.last_truncated} limit; "
                    f"pass --max-tokens N for longer replies]"
                )


def _is_model_or_adapter(path: Path) -> bool:
    return (path / "config.json").is_file() or (path / "adapter_config.json").is_file()


def _is_adapter_only(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and not (path / "config.json").is_file()


def _model_dir(path: str) -> Path:
    model = Path(path)
    if _is_model_or_adapter(model):
        return model
    if model.is_dir():
        candidates: list[Path] = []
        if (model / "receipt.json").is_file():
            from actuator.audit.receipt import read_receipt

            exported = read_receipt(model).get("export") or {}
            recorded_path = exported.get("path") if exported.get("performed") else None
            if recorded_path:
                rec = Path(str(recorded_path))
                candidates.append(rec)
                candidates.append(model / rec.name)
            kept = exported.get("kept") or {}
            if kept.get("path"):
                kept_p = Path(str(kept["path"]))
                candidates.append(kept_p)
                candidates.append(model / kept_p.name)
        candidates += [
            model / "export-native",
            model / "export-adapter",
            model / "export-native.scoring",
            model / "adapter",
        ]
        for cand in candidates:
            if cand.is_dir() and _is_model_or_adapter(cand):
                return cand
    raise ActuatorRefusal(
        f"{model} is not a model directory (no config.json or adapter_config.json). Give a run "
        f"directory, its export-adapter or export-native directory, or any save_pretrained model "
        f"or LoRA adapter directory."
    )


def _run_inputs(model: Path) -> dict[str, Any]:
    """Load options for an adapter dir that belongs to a run (``model_args``, ``chat_template``,
    and pinned ``base_revision`` from the run's receipt when matching the adapter's base)."""
    if not _is_adapter_only(model) or not (model.parent / "receipt.json").is_file():
        return {}
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.schema import hub_source

    receipt = read_receipt(model.parent)
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    bound = {role: (sources.get(role) or {}).get("effective") for role in sources}
    out: dict[str, Any] = {
        "model_args": dict((receipt.get("training") or {}).get("model_args") or {}),
    }
    if bound.get("chat_template"):
        out["chat_template"] = bound["chat_template"]
    orig_model = bound.get("model") or (receipt.get("run") or {}).get("model")
    if orig_model:
        orig_name, orig_rev = hub_source(str(orig_model))
        try:
            cfg = json.loads((model / "adapter_config.json").read_text(encoding="utf-8"))
            base_name, base_rev = hub_source(str(cfg.get("base_model_name_or_path", "")))
        except (OSError, ValueError):
            base_name, base_rev = "", None
        if base_rev is None and orig_rev is not None and base_name == orig_name:
            out["base_revision"] = orig_rev
    return out


def _shared_adapter_compare(
    model: Path,
    beside: tuple[str, str | None],
    images: bool,
    beside_images: bool,
    settings: dict[str, Any],
    own_inputs: dict[str, Any],
    compare_inputs: dict[str, Any],
) -> tuple[Any, Any] | None:
    """When ``model`` is a LoRA adapter and ``beside`` is its own base model, load the base ONCE
    and toggle the adapter off/on for ``--compare`` instead of loading two copies of the base."""
    if not _is_adapter_only(model) or images != beside_images:
        return None
    from actuator.adapters.inference.chat import load_chat_adapter_compare
    from actuator.recipes.schema import hub_source

    try:
        cfg = json.loads((model / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw_base = cfg.get("base_model_name_or_path")
    if not raw_base:
        return None
    adapter_base_name, adapter_base_rev = hub_source(str(raw_base))
    if adapter_base_rev is None and cfg.get("revision"):
        adapter_base_rev = str(cfg["revision"])
    if adapter_base_rev is None:
        adapter_base_rev = own_inputs.get("base_revision")
    beside_name, beside_rev = beside
    if adapter_base_name != beside_name:
        return None
    if adapter_base_rev is not None and beside_rev is not None and adapter_base_rev != beside_rev:
        return None
    effective_rev = beside_rev if beside_rev is not None else adapter_base_rev
    merged_model_args = {**(own_inputs.get("model_args") or {}), **(compare_inputs.get("model_args") or {})}
    chat_template = compare_inputs.get("chat_template") or own_inputs.get("chat_template")
    with _loading(str(model)):
        return load_chat_adapter_compare(
            model,
            base_model=beside_name,
            base_revision=effective_rev,
            images=images,
            original_tokenizer=compare_inputs.get("tokenizer"),
            chat_template=chat_template,
            model_args=merged_model_args or None,
            **settings,
        )


def _original(model: Path) -> tuple[str, dict[str, Any]]:
    """``(model, inputs)``: the model the run started from, and every other input its verdict's
    load of it took (``flows._measure_untouched``), as ``load_chat``'s keyword arguments, read
    from the receipt beside the run's export directory (or from ``adapter_config.json`` for a
    standalone LoRA adapter directory)."""
    from actuator.audit.receipt import read_receipt

    if not (model.parent / "receipt.json").is_file():
        if _is_adapter_only(model):
            try:
                cfg = json.loads((model / "adapter_config.json").read_text(encoding="utf-8"))
                raw_base = cfg.get("base_model_name_or_path")
                if raw_base:
                    base = str(raw_base)
                    rev = cfg.get("revision")
                    if rev and "@" not in base and not Path(base).exists():
                        base = f"{base}@{rev}"
                    return base, {}
            except (OSError, ValueError):
                pass
        raise ActuatorRefusal(
            f"--compare alone compares with the model a run started from, which its receipt "
            f"names, and {model.parent} holds no receipt.json. Name the model to compare with: "
            f"--compare owner/repo@revision, or --compare DIRECTORY."
        )
    receipt = read_receipt(model.parent)
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    bound = {role: (sources.get(role) or {}).get("effective") for role in sources}
    return bound.get("model") or str(receipt["run"]["model"]), {
        "tokenizer": bound.get("tokenizer"),
        "chat_template": bound.get("chat_template"),
        "model_args": dict((receipt.get("training") or {}).get("model_args") or {}),
    }


def _where(spec: str) -> tuple[str, str | None]:
    """What ``load_chat`` loads for ``spec`` and at which revision: a model directory as it is,
    a Hub id split at its ``@revision`` (``recipes.schema.hub_source``, the rule ``train``
    reads ``--model`` by)."""
    from actuator.recipes.schema import hub_source

    return hub_source(spec)


@contextmanager
def _loading(model: str) -> Iterator[None]:
    """A missing extra, or a model that is not there to load, as the refusal that names the
    fix; around everything chat asks the adapter before a model answers."""
    try:
        yield
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            f"actuator chat needs the [trl] extra ({exc.name} is not installed): "
            f'pip install "actuator-train[trl]"'
        ) from exc
    except OSError as exc:
        raise ActuatorRefusal(f"{model} cannot be loaded for chat: {exc}") from exc


def _images(
    model: str, revision: str | None, image: str | None, inputs: dict[str, Any] | None = None
) -> bool:
    """Whether ``model`` loads for images (the adapter's ``chat_images``, with the load options of
    ``inputs``, :func:`_original`'s). Given ``--image``, a model that cannot see a picture is
    refused here, before any model loads: a folder in these words, whether it is the chat's own
    model or the one beside it, and a Hub model by the adapter, which finds it has no image-text
    classes."""
    from actuator.adapters.inference.chat import chat_images

    model_args = (inputs or {}).get("model_args")
    with _loading(model):
        takes = chat_images(
            model, revision=revision, image=image is not None, model_args=model_args
        )
    if image is not None and not takes:
        raise ActuatorRefusal(
            f"--image {image}: {model} reads text only (it holds no processor, the part that "
            f"turns a picture into the model's input), so it cannot be shown one. Chat with it "
            f"without --image, or give the export of a run trained on examples with images. "
            f"Nothing was loaded."
        )
    return takes


def _thinking(model: Path, thinking: bool | None) -> bool | None:
    """What the chat's model gives its chat template's thinking switch (the adapter's
    ``chosen_thinking``, on its ``thinking_of``): ``--thinking`` or ``--no-thinking`` as given,
    else the setting its run trained with, else nothing; a flag its template has no switch for is
    refused here, before any model loads."""
    from actuator.adapters.inference.chat import thinking_of

    with _loading(str(model)):
        offered, trained = thinking_of(model)
    return chosen_thinking(model, thinking, offered, trained)


def _shown(message: dict[str, Any], picture: dict[str, Any]) -> dict[str, Any]:
    """``message`` with ``picture`` before its text, the order of transformers' own chat with a
    picture (``pipelines/image_text_to_text.py:78-95``, 5.15.1)."""
    content = message["content"]
    text = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    return {**message, "content": [picture, *text]}


def _load(
    model: str,
    revision: str | None,
    images: bool,
    settings: dict[str, Any],
    inputs: dict[str, Any] | None = None,
) -> Any:
    from actuator.adapters.inference.chat import load_chat

    with _loading(model):
        return load_chat(model, revision=revision, images=images, **settings, **(inputs or {}))
