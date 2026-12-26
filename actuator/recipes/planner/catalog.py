# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Auto-derived Studio block catalog from ``STEP_BLOCKS`` and ``recipes/schema``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from actuator.recipes.registry import STEP_BLOCKS
from actuator.recipes.schema import HEADS
from actuator.recipes.schema.options import accepted, option
from actuator.recipes.schema.places import bare_names, described, every_setting, words
from actuator.recipes.stages import (
    AGENT_TASK_STEP_KINDS,
    CANONICAL_STAGE_INDEX,
    EXECUTABLE_BLOCK_KINDS,
    TRAINING_RECIPE_KINDS,
    method_of,
)

_STANDALONE_ONLY = frozenset({"eval_heldout", "mergekit"})
_OWN_FIELDS_ONLY = frozenset((*HEADS, "abliterate"))
_OF_TRAINING = (
    "transform.dataset",
    "budget.steps",
    "budget.epochs",
    "training.engine",
    "quantization",
    "lora.r",
    "training.learning_rate",
    "export.format",
)
_LATER = frozenset({"budget.epochs", "training.learning_rate", "export.format"})
_WORDS = json.loads(Path(__file__).with_name("catalog_fields.json").read_text(encoding="utf-8"))
_KINDS = {
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "array": "string_list",
    "object": "json",
}
_CAPITALS = {"acl": "ACL", "qat": "QAT", "lora": "LoRA", "kv": "KV", "api": "API", "r": "LoRA rank"}


def _field(path: str, about: dict[str, Any], start: Any, **more: Any) -> dict[str, Any]:
    name = path.rpartition(".")[2]
    forms = [one for one in about.get("anyOf", [about]) if one.get("type") != "null"]
    said = _WORDS["fields"].get(path, _WORDS["fields"].get(name, {}))
    kinds = {_KINDS.get(one.get("type"), "string") for one in forms}
    found = words(about) if kinds != {"string_list"} else None
    choices = said.get("choices") or [*map(str, found or ())]
    kind = "boolean" if isinstance(start, bool) else (kinds.pop() if len(kinds) == 1 else "string")
    whole = " ".join(_CAPITALS.get(word, word) for word in name.split("_"))
    return {
        "name": name,
        "label": whole[0].upper() + whole[1:],
        "type": "select" if choices else kind,
        "section": "config",
        "path": path,
        "default": about.get("default") if start is None else start,
        "choices": choices if start or not choices else ["", *choices],
        "placeholder": "",
        "description": about.get("description", ""),
        "required": False,
        "advanced": False,
        **{k: v for k, v in said.items() if k != "choices"},
        **more,
    }


def _fields(kind: str) -> list[dict[str, Any]]:
    method = method_of(kind)
    trains = kind in (*TRAINING_RECIPE_KINDS, "coopt") and kind not in _OWN_FIELDS_ONLY
    mine = bare_names(method) if method else {}
    all_settings = every_setting()
    found = (
        [
            _field(
                p, described(all_settings[p].field), None, section="recipe", advanced=p in _LATER
            )
            for p in _OF_TRAINING
        ]
        if trains
        else []
    )
    named = {f["name"] for f in found}
    for name, start in STEP_BLOCKS[kind].shows.items():
        if name not in named:
            about = option(kind, name) or described(all_settings[mine[name]].field)
            found.append(_field(name, about, start))
    return found


def build_block_catalog() -> dict[str, Any]:
    """Every executable block in stage order with Studio inspector fields."""
    offered = sorted(
        (k for k in EXECUTABLE_BLOCK_KINDS if k not in _STANDALONE_ONLY),
        key=lambda k: (CANONICAL_STAGE_INDEX[k], STEP_BLOCKS[k].sort_key, k),
    )
    blocks = [
        {
            "kind": kind,
            "label": STEP_BLOCKS[kind].title,
            "description": STEP_BLOCKS[kind].studio_summary or STEP_BLOCKS[kind].summary,
            "stage_index": int(CANONICAL_STAGE_INDEX[kind]),
            "stage_label": _WORDS["stages"][str(int(CANONICAL_STAGE_INDEX[kind]))][0],
            "default_config": {n: v for n, v in STEP_BLOCKS[kind].shows.items() if v is not None},
            "requires_recipe": kind in TRAINING_RECIPE_KINDS,
            "requires_expert_abliteration": kind == "abliterate",
            "requires_linux_docker": kind in AGENT_TASK_STEP_KINDS,
            "requires_cuda_gpus": STEP_BLOCKS[kind].cuda_gpus,
            "inputs_hint": list(STEP_BLOCKS[kind].inputs_hint),
            "outputs_hint": list(STEP_BLOCKS[kind].outputs_hint),
            "allowed_config_keys": sorted(
                accepted(kind) | set(bare_names(method_of(kind)) if method_of(kind) else ())
            ),
            "fields": _fields(kind),
        }
        for kind in offered
    ]
    stage_map = {b["stage_index"]: b["stage_label"] for b in blocks}
    return {
        "blocks": blocks,
        "stages": [
            {"index": i, "label": label, "description": _WORDS["stages"][str(i)][1]}
            for i, label in sorted(stage_map.items())
        ],
        "comments_policy": "leading_header_preserved",
    }
