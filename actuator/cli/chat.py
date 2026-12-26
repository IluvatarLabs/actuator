"""``actuator chat``: interactive or ``--json`` one-turn chat, with ``--compare`` and ``--image``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from actuator import engine
from actuator.actuators.quantize import is_adapter, kept_model
from actuator.adapters.inference import chat as sessions
from actuator.adapters.inference.transformers import adapter_base, named
from actuator.cli.commands.export_helpers import NOT_A_MODEL, run_export_sibling
from actuator.cli.declare import arg, flag, given
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.types import started_from
from actuator.recipes.schema import hub_source

ORIGINAL = "original"
ChatFlags = {
    "artifact": arg(
        "a model or run directory: a run folder, its export-adapter or export-native, or any saved model/adapter"
    ),
    "json": flag(
        'one turn: {"messages": [...]} on stdin, {"message": {...}} on stdout; with --compare, '
        'also {"compared": {"model": ..., "message": {...}}}, the compared model answering '
        '"compared_messages", its own history, when stdin carries one',
        False,
    ),
    "compare": flag(
        "put each message to a second model too and show both replies: MODEL is "
        "owner/repo@revision or a model directory; given alone (after the model directory), the "
        "model the run started from, read from its receipt",
        metavar="MODEL",
        nargs="?",
        const=ORIGINAL,
    ),
    "image": flag(
        "a picture (a .jpg or a .png, say) to show the model with your first message (with "
        "--json, with the last message); only a model trained on examples with images can see one",
        metavar="FILE",
    ),
    "temperature": flag(
        "0 always gives the model's most likely reply; above 0, for example 0.7, replies are "
        "sampled and vary more (default: the model's own settings; 0 with --compare, so the two "
        "replies differ only by the model)",
        float,
    ),
    "max_tokens": flag(
        f"the longest reply, in tokens (default: the model's own, at least {sessions.MAX_NEW_TOKENS_FLOOR} "
        "where its context has room)",
        int,
        "N",
    ),
    "thinking": flag(
        "turn a reasoning model's thinking on, or off with --no-thinking, where its chat template "
        "has the switch; with --compare, both models where each has it (default: as its run "
        "trained it, else the chat template's own)",
        action=argparse.BooleanOptionalAction,
    ),
    "kv_cache": flag(
        "compress full-attention KV cache during local generation to cut long-context memory: "
        "int4 (~3.8x smaller KV on long contexts, near-lossless) or int3 (~5.0x smaller KV, "
        "lowest memory); off by default",
        metavar="MODE",
    ),
}


def run(args: argparse.Namespace) -> int:
    if not args.json:
        return _chat(args, sys.stdout)
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        return _chat(args, stdout)


@dataclass
class _Side:
    name: str
    revision: str | None = None
    read_with: dict[str, Any] = field(default_factory=dict)
    images: bool = False

    @contextmanager
    def loading(self) -> Iterator[None]:
        try:
            yield
        except ModuleNotFoundError as exc:
            extra = "mlx" if str(exc.name or "").startswith("mlx") else "trl"
            raise engine.missing(
                f"actuator chat needs the [{extra}] extra ({exc.name} is not installed)",
                extra,
            ) from exc
        except OSError as exc:
            raise ActuatorRefusal(f"{self.name} cannot be loaded for chat: {exc}") from exc

    def look(self, image: str | None) -> None:
        with self.loading():
            self.images = sessions.chat_images(
                self.name,
                revision=self.revision,
                image=image is not None,
                model_args=self.read_with.get("model_args"),
            )
        if image is not None and not self.images:
            raise ActuatorRefusal(
                f"--image {image}: {self.name} reads text only (it holds no processor, the part "
                "that turns a picture into the model's input), so it cannot be shown one. Chat "
                "with it without --image, or give the export of a run trained on examples with "
                "images. Nothing was loaded."
            )

    def load(self, settings: dict[str, Any]) -> Any:
        with self.loading():
            return sessions.load_chat(
                self.name, revision=self.revision, images=self.images, **settings, **self.read_with
            )


def open_chat(
    artifact: str | Path, compare: str | None = None, *, image: str | None = None, **settings: Any
) -> tuple[Path, Any, str | None, Any]:
    """Load ``artifact`` (and optional comparison model) and return ``(dir, chat, name, other)``."""
    sessions.require_settings(**settings)
    model = _model_dir(artifact)
    started = started_from(model)
    ours = _Side(str(model))
    ours.look(image)
    with ours.loading():
        offered, trained = sessions.thinking_of(model)
    settings["thinking"] = sessions.chosen_thinking(
        model, settings.get("thinking"), offered, trained
    )
    if is_adapter(model):
        ours.read_with = {k: started[k] for k in ("model_args", "chat_template")}
    if compare is None:
        return model, ours.load(settings), None, None
    theirs = _Side(compare)
    if compare == ORIGINAL:
        if started["model"] is None:
            declared = adapter_base(str(model))
            if declared is not None:
                started["model"] = named(declared)
        if started["model"] is None:
            raise ActuatorRefusal(
                f"--compare alone compares with the model a run started from, which its receipt "
                f"names, and {model.parent} holds no receipt.json. Name the model to compare with: "
                "--compare owner/repo@revision, or --compare DIRECTORY."
            )
        compare = started["model"]
        theirs.read_with = {k: v for k, v in started.items() if k != "model"}
    theirs.name, theirs.revision = hub_source(compare)
    if image is not None:
        theirs.look(image)
    if settings.get("temperature") is None:
        settings["temperature"] = 0.0
    both = _one_loaded(model, ours, theirs, settings)
    if both is not None:
        return model, both[0], compare, both[1]
    return model, ours.load(settings), compare, theirs.load(settings)


def _shown(message: dict[str, Any], picture: dict[str, Any] | None) -> dict[str, Any]:
    if picture is None:
        return message
    content = message["content"]
    text = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    return {**message, "content": [picture, *text]}


def _chat(args: argparse.Namespace, stdout: TextIO) -> int:
    asked = given(args, ChatFlags)
    as_json = asked.pop("json")
    model, answer, other, compare = open_chat(**asked)
    picture = None if args.image is None else sessions.image_part(args.image)
    if as_json:
        turn = json.load(sys.stdin)
        said = [
            [*msgs[:-1], _shown(msgs[-1], picture)]
            for msgs in (turn["messages"], turn.get("compared_messages") or turn["messages"])
        ]
        out: dict[str, Any] = {"message": answer(said[0])}
        if compare is not None:
            out["compared"] = {"model": other, "message": compare(said[1])}
        print(json.dumps(out), file=stdout)
        return 0
    also = "" if other is None else f", and {other} beside it"
    if picture is not None:
        also += f"; your first message shows {args.image}"
    if args.kv_cache is not None:
        also += f"; kv-cache: {args.kv_cache}"
    print(f"chatting with {model}{also} (an empty line ends the conversation)")
    models = {"model": answer, "original" if args.compare == ORIGINAL else "compared": compare}
    histories: dict[str, list[dict[str, Any]]] = {name: [] for name, fn in models.items() if fn}
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            return 0
        turn = _shown({"role": "user", "content": text}, picture)
        picture = None
        for name, history in histories.items():
            history.append(turn)
            history.append(models[name](history))
            print(f"{name}> {history[-1]['content']}")
            limit = getattr(models[name], "last_truncated", None)
            if limit:
                print(
                    f"  [reply reached --max-tokens {limit} limit; pass --max-tokens N for longer replies]"
                )


def _model_dir(path: str | Path) -> Path:
    model = Path(path)
    if (model / "config.json").is_file() or is_adapter(model):
        return model
    if model.is_dir():
        found = kept_model(model)
        if found is not None:
            return found[0]
    sibling = run_export_sibling(model)
    if sibling is not None:
        raise ActuatorRefusal(
            f"{model} does not exist (this run saved {sibling}); pass {model.parent} or {sibling} instead."
        )
    raise ActuatorRefusal(f"{model} {NOT_A_MODEL}")


def _one_loaded(
    model: Path, ours: _Side, theirs: _Side, settings: dict[str, Any]
) -> tuple[Any, Any] | None:
    base = adapter_base(str(model)) if is_adapter(model) else None
    if base is None or base[0] != theirs.name or ours.images != theirs.images:
        return None
    if None not in (base[1], theirs.revision) and base[1] != theirs.revision:
        return None
    read = {**ours.read_with, **{k: v for k, v in theirs.read_with.items() if v}}
    with ours.loading():
        return sessions.load_chat_adapter_compare(
            model,
            base_model=theirs.name,
            base_revision=theirs.revision if theirs.revision is not None else base[1],
            images=ours.images,
            original_tokenizer=read.get("tokenizer"),
            chat_template=read.get("chat_template"),
            model_args=read.get("model_args") or None,
            **settings,
        )
