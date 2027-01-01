"""Undoable attribute patches on live modules, and the report of a part that stood aside."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any


class Patches:
    """Attributes set on objects, remembered so that :meth:`undo` puts back what was there."""

    def __init__(self) -> None:
        self._before: list[tuple[Any, str, bool, Any]] = []

    def set(self, obj: Any, name: str, value: Any) -> None:
        own = vars(obj)
        self._before.append((obj, name, name in own, own.get(name)))
        setattr(obj, name, value)

    def undo(self) -> None:
        while self._before:
            obj, name, owned, value = self._before.pop()
            if owned:
                setattr(obj, name, value)
            else:
                vars(obj).pop(name, None)


def inactive(why_not: str, **facts: Any) -> dict[str, Any]:
    """The install report of a fast-path part that changed nothing."""
    return {"active": False, "modules": 0, **facts, "why_not": why_not}


def base_of(model: Any) -> Any:
    """The model inside a PEFT wrapper, or ``model`` itself."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def model_and_base(model: Any) -> list[Any]:
    base = base_of(model)
    return [model] if base is model else [model, base]


@contextlib.contextmanager
def eval_mode(target: Any) -> Iterator[None]:
    """Temporarily flip ``.training`` off on ``target`` (a module or iterable of modules)."""
    items = target.modules() if hasattr(target, "modules") else target
    flipped = [m for m in items if m.training is True]
    for m in flipped:
        m.training = False
    try:
        yield
    finally:
        for m in flipped:
            m.training = True


def unwrapped_forward(forward: Any) -> Any:
    """A layer class's own ``forward``, without transformers' checkpointing wrapper around it."""
    code = getattr(forward, "__code__", None)
    wrapped = getattr(forward, "__wrapped__", None)
    inside = code is not None and code.co_name == "forward_with_checkpointing"
    return wrapped if inside and callable(wrapped) else forward


def code_of(forward: Any) -> tuple[Any, ...] | None:
    """What a function does, equal between two functions written the same."""
    code = getattr(forward, "__code__", None)
    if code is None:
        return None
    signature = (code.co_varnames, code.co_argcount, code.co_kwonlyargcount, code.co_flags)
    return code.co_code, code.co_names, code.co_consts, signature
