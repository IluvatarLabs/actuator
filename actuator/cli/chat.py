"""``actuator chat``: talk to a trained model, one reply per turn; with ``--compare``, the same
message goes to a second model and both replies are shown side-by-side (the original model by
default).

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
with, else its chat template's own (``--thinking``, ``--no-thinking``).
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
from actuator.errors import ActuatorRefusal, install_command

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
    parser.add_argument(
        "--memory",
        default=None,
        metavar="PATH",
        help=(
            "optional JSONL file for persistent episodic memory across long or resumed chats "
            "(loads existing records if PATH exists and saves atomically after each turn)"
        ),
    )
    parser.add_argument(
        "--memory-window",
        type=int,
        default=6,
        metavar="N",
        help=(
            "number of recent prior turns kept verbatim when --memory is used (default: 6; "
            "older turns are recalled on demand)"
        ),
    )
    parser.add_argument(
        "--kv-cache",
        default=None,
        metavar="MODE",
        help=(
            "compress full-attention KV cache during local generation to cut long-context "
            "memory: int4 (~3.8x smaller KV on long contexts, near-lossless) or int3 (~5.0x "
            "smaller KV, lowest memory); off by default"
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
    raw_kv_cache = getattr(args, "kv_cache", None)
    require_settings(
        args.temperature, args.max_tokens, args.thinking, kv_cache=raw_kv_cache
    )  # first, before any load
    kv_cache_mode: str | None = None
    if raw_kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_cache_mode = normalize_kv_cache_mode(raw_kv_cache)
    memory_arg = getattr(args, "memory", None)
    memory_window = getattr(args, "memory_window", 6)
    if isinstance(memory_window, bool) or not isinstance(memory_window, int) or memory_window < 1:
        raise ActuatorRefusal(
            f"--memory-window {memory_window}: give the recent turn window as a whole number, "
            f"1 or more. Nothing was loaded."
        )
    memory_path: Path | None = None
    memory: Any = None
    if memory_arg is not None:
        raw_mem = str(memory_arg).strip()
        if not raw_mem:
            raise ActuatorRefusal(
                "--memory: give a JSONL file path (for example, chat-memory.jsonl). "
                "Nothing was loaded."
            )
        memory_path = Path(raw_mem).expanduser()
        memory = _load_memory(memory_path)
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
        "kv_cache": kv_cache_mode,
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
        own_load_inputs = (
            {**own_inputs, "memory": memory, "memory_window_turns": memory_window}
            if memory is not None and beside is None
            else own_inputs
        )
        answer = _load(str(model), None, images, settings, own_load_inputs)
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
        if compare is not None and memory is not None:
            from actuator.adapters.inference.chat import prepare_memory_messages

            history = messages if theirs is None else theirs
            main_prompt, pending_user = prepare_memory_messages(messages, memory, memory_window)
            compare_prompt, _ = prepare_memory_messages(history, memory, memory_window)
            out: dict[str, Any] = {
                "message": answer(main_prompt),
                "compared": {"model": other, "message": compare(compare_prompt)},
            }
            if pending_user is not None:
                memory.ingest_turn(pending_user, role="user")
            if memory_path is not None:
                memory.save(memory_path)
        else:
            out = {"message": answer(messages)}
            if memory is not None and memory_path is not None:
                memory.save(memory_path)
            if compare is not None:
                history = messages if theirs is None else theirs
                out["compared"] = {"model": other, "message": compare(history)}
        print(json.dumps(out), file=stdout)
        return 0
    with_other = f", and {other} beside it" if other is not None else ""
    showing = f"; your first message shows {args.image}" if picture is not None else ""
    with_memory = f"; memory: {memory_arg}" if memory_arg is not None else ""
    with_kv = f"; kv-cache: {kv_cache_mode}" if kv_cache_mode is not None else ""
    print(
        f"chatting with {model}{with_other}{showing}{with_memory}{with_kv} "
        f"(an empty line ends the conversation)"
    )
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
        if compare is not None and memory is not None:
            from actuator.adapters.inference.chat import prepare_memory_messages

            mine.append(turn)
            theirs.append(turn)
            mine_prompt, pending_user = prepare_memory_messages(mine, memory, memory_window)
            theirs_prompt, _ = prepare_memory_messages(theirs, memory, memory_window)
            mine.append(answer(mine_prompt))
            print(f"model> {mine[-1]['content']}")
            if getattr(answer, "last_truncated", None):
                print(
                    f"  [reply reached --max-tokens {answer.last_truncated} limit; "
                    f"pass --max-tokens N for longer replies]"
                )
            theirs.append(compare(theirs_prompt))
            print(f"{label}> {theirs[-1]['content']}")
            if getattr(compare, "last_truncated", None):
                print(
                    f"  [reply reached --max-tokens {compare.last_truncated} limit; "
                    f"pass --max-tokens N for longer replies]"
                )
            if pending_user is not None:
                memory.ingest_turn(pending_user, role="user")
            if memory_path is not None:
                memory.save(memory_path)
        else:
            mine.append(turn)
            mine.append(answer(mine))
            if memory is not None and memory_path is not None:
                memory.save(memory_path)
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


def _load_memory(path: Path) -> Any:
    """Load an existing JSONL episodic memory file, or start fresh when ``path`` does not exist."""
    from actuator.adapters.inference.episodic_memory import EpisodicMemory

    for ancestor in path.parents:
        if (ancestor.exists() or ancestor.is_symlink()) and not ancestor.is_dir():
            raise ActuatorRefusal(
                f"--memory {path}: parent path {ancestor} is a file, not a directory. "
                f"Nothing was loaded."
            )
    if path.is_dir():
        raise ActuatorRefusal(
            f"--memory {path}: that is a directory, not a JSONL file. Nothing was loaded."
        )
    if not path.exists():
        return EpisodicMemory()
    try:
        return EpisodicMemory.load(path)
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"--memory {path}: could not load episodic memory ({exc}). Nothing was loaded."
        ) from exc


def _is_model_or_adapter(path: Path) -> bool:
    return (path / "config.json").is_file() or (path / "adapter_config.json").is_file()


def _is_adapter_only(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and not (path / "config.json").is_file()


def _run_export_sibling(model: Path) -> Path | None:
    """When ``model`` is a missing ``export-adapter`` or ``export-native`` inside a run folder
    that saved the other one, return that existing sibling path."""
    expanded = model.expanduser()
    if expanded.exists() or expanded.name not in ("export-adapter", "export-native"):
        return None
    if not (expanded.parent / "receipt.json").is_file():
        return None
    other = "export-native" if expanded.name == "export-adapter" else "export-adapter"
    sibling_expanded = expanded.parent / other
    return (model.parent / other) if _is_model_or_adapter(sibling_expanded) else None


def _model_dir(path: str) -> Path:
    """The model ``path`` names: a model or LoRA adapter folder as it is; a run's folder, the
    model it kept (``quantize.kept_model``, the one rule export, push, judging and the app find a
    run's model by)."""
    model = Path(path)
    if _is_model_or_adapter(model):
        return model
    if model.is_dir():
        from actuator.actuators.quantize import kept_model

        found = kept_model(model)
        if found is not None:
            return found[0]
    sibling = _run_export_sibling(model)
    if sibling is not None:
        raise ActuatorRefusal(
            f"{model} does not exist (this run saved {sibling}); "
            f"pass {model.parent} or {sibling} instead."
        )
    raise ActuatorRefusal(
        f"{model} is not a model directory (no config.json or adapter_config.json). Give a run "
        f"directory, its export-adapter or export-native directory, or any save_pretrained model "
        f"or LoRA adapter directory."
    )


def _run_inputs(model: Path) -> dict[str, Any]:
    """Load options for an adapter dir that belongs to a run (``model_args`` and
    ``chat_template`` from the run's receipt). The original it goes onto, pinned, is the one
    rule's (``inference.transformers.adapter_base``)."""
    if not _is_adapter_only(model) or not (model.parent / "receipt.json").is_file():
        return {}
    from actuator.audit.receipt import read_receipt

    receipt = read_receipt(model.parent)
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    bound = {role: (sources.get(role) or {}).get("effective") for role in sources}
    out: dict[str, Any] = {
        "model_args": dict((receipt.get("training") or {}).get("model_args") or {}),
    }
    if bound.get("chat_template"):
        out["chat_template"] = bound["chat_template"]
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
    from actuator.adapters.inference.transformers import adapter_base

    found = adapter_base(str(model))
    if found is None:
        return None
    adapter_base_name, adapter_base_rev = found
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
        if _is_adapter_only(model):  # an adapter of no run: the base its configuration names
            from actuator.adapters.inference.transformers import adapter_base, named

            found = adapter_base(str(model))
            if found is not None:
                return named(found), {}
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
            f"{install_command('trl')}"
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
