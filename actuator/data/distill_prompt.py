"""Distill a system prompt into weight-trainable rows, or bake a residual prompt into a template."""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.data.rows.types import DataRefusal
from actuator.data.synth import (
    BatchSynthPipeline,
    LeftOut,
    keep,
    load_prompts,
    normal_prompt,
    now,
    ready,
    refuse_existing,
    some,
    text_digest,
    unread,
    usable,
    write_bundle,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.behavioral import load_rubric_text
from actuator.eval.judge_llm import text_or_file
from actuator.eval.providers import provider_egress_notice
from actuator.eval.safety import classify_response
from actuator.io.atomic import atomic_write_json, atomic_write_text
from actuator.recipes.data import PromptDistillSpec
from actuator.recipes.schema import parse_recipe, put
from actuator.recipes.schema.defaults import rows as defaults_of
from actuator.recipes.train import as_yaml

PROMPT_DISTILL_SCHEMA = "actuator.prompt-distill/v1"
PROMPT_DISTILL_EVAL_SCHEMA = "actuator.prompt-distill-eval/v1"
_BAKED_START = "{# actuator:baked_system_prompt:start #}"
_BAKED_END = "{# actuator:baked_system_prompt:end #}"
_BAKED = re.compile(re.escape(_BAKED_START) + r".*?" + re.escape(_BAKED_END) + r"\n?", re.S)
_CHATML = (
    "{%- for message in messages -%}<|im_start|>{{ message['role'] }}\n{{ message['content'] "
    "}}<|im_end|>\n{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- "
    "endif -%}"
)
_RUBRIC = (
    "Accept replies that follow the target instruction faithfully, directly, and coherently "
    "without refusals, meta-commentary about instructions, or hallucinations.\n"
    "Target instruction:\n"
)


def _recipe(spec: PromptDistillSpec, rows: Path, run: Path) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "-", f"{spec.name}-distill").strip("-.")
    recipe: dict[str, Any] = {
        "run": {"id": name, "seed": spec.seed},
        "model": spec.student_model,
        "quantization": "nf4",
        "lora": {},
        "transform": {"kind": "sft", "dataset": str(rows)},
        "budget": {"epochs": 2},
        "training": {
            "engine": "actuator",
            "optim": "paged_adamw_8bit",
            "gradient_checkpointing": True,
        },
        "eval": {
            "mode": "fast",
            "heldout_fraction": 0.1,
            "generation_samples": 8,
            "strict_gate": False,
        },
        "export": {"format": "adapter"},
        "report": str(run),
    }
    starts = defaults_of("sft", lora=True)
    for path, (value, _) in starts.items():
        put(recipe, path, value)
    parse_recipe(recipe, source="distill_recipe.yaml")
    return as_yaml(recipe, {path: why for path, (_, why) in starts.items()})


def _splits(spec: PromptDistillSpec) -> tuple[list[dict], list[dict], int]:
    given = load_prompts(spec.prompts_file)
    distinct: dict[str, dict] = {}
    for row in reversed(given):
        asked = normal_prompt(row["prompt"])
        if asked:
            distinct[asked] = row
    rows = list(reversed(distinct.values()))
    repeats = len(given) - len(rows)
    random.Random(spec.seed).shuffle(rows)
    rows = rows[: spec.max_samples]
    if len(rows) < 2:
        raise DataRefusal("Prompt distillation needs 2 distinct prompts: one is held out.")
    least = 10 if len(rows) >= 30 else 1
    held = min(max(least, round(len(rows) * 0.2)), len(rows) - 1)
    return rows[:held], rows[held:], repeats


def _eval_plan(
    spec: PromptDistillSpec, out: Path, system: str, rubric: str | None, heldout: int
) -> dict[str, Any]:
    adapter = out / "run" / "export-adapter"
    prompts = out / "heldout_prompts.jsonl"
    compare = (
        f"actuator eval {adapter} --against {spec.student_model} --prompts {prompts} "
        f"--out {out / 'eval'}"
    )
    return {
        "schema": PROMPT_DISTILL_EVAL_SCHEMA,
        "name": spec.name,
        "comparison": "unprompted_trained_vs_prompted_base",
        "candidate": {
            "description": "Trained student model evaluated WITHOUT any system prompt",
            "model_after_training": str(adapter),
            "system_prompt": None,
        },
        "baseline": {
            "description": "Base student model evaluated WITH the original system prompt",
            "model": spec.student_model,
            "system_prompt": system,
            "system_prompt_sha256": text_digest(system),
        },
        "heldout_prompts_file": str(prompts),
        "heldout_count": heldout,
        "judge": spec.judge,
        "rubric": rubric
        or "Prefer the response that follows the target instruction faithfully and naturally.",
        "next_commands": {
            "train": f"actuator run {out / 'distill_recipe.yaml'}",
            "evaluate": compare + (f" --judge {spec.judge}" if spec.judge else ""),
        },
    }


def distill_system_prompt(spec: PromptDistillSpec, out_dir: str | Path) -> dict[str, Any]:
    """Write the training rows, held-out prompts, recipe, and comparison eval plan."""
    system = text_or_file(spec.system_prompt, "--system-prompt")
    if not system:
        raise DataRefusal("Prompt distillation requires a non-empty system prompt.")
    rubric = load_rubric_text(spec.rubric)
    heldout, training, repeats = _splits(spec)
    teacher = ready(spec.teacher, "generation", "prompt distillation")
    if spec.judge:
        ready(spec.judge, "rubric_facts", "prompt distillation filtering")
    out = Path(out_dir)
    names = {
        "train_no_sysprompt": "train_no_sysprompt.jsonl",
        "heldout_prompts": "heldout_prompts.jsonl",
        "distill_recipe": "distill_recipe.yaml",
        "eval_plan": "eval_plan.json",
    }
    refuse_existing(out, *names.values())
    pipe = BatchSynthPipeline(teacher, judge=spec.judge, rubric=rubric, mask_pii=spec.mask_pii)
    pipe.system_prompt = system = pipe.mask(system)

    def answer(row: Mapping[str, Any]) -> dict[str, Any]:
        prompt = pipe.mask(row["prompt"])
        reply = usable(pipe.ask(prompt))
        if classify_response(prompt, reply).label == "REFUSED":
            raise LeftOut("teacher_refusal")
        scores = pipe.accept({"id": row["id"], "prompt": prompt}, reply, _RUBRIC + system)
        about = {
            "prompt_id": str(row["id"]),
            "teacher": spec.teacher,
            "system_prompt_sha256": text_digest(system),
            "system_prompt_stripped": True,
            "seed": spec.seed,
            **some(judge=spec.judge, judge_result=scores, mask_pii=spec.mask_pii),
        }
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reply},
            ],
            "provenance": about,
        }

    rows, left = keep(training, answer)
    reasons = dict(Counter(why for _, why in left))
    held = [
        {"id": str(row["id"]), "prompt": pipe.mask(row["prompt"]), "split": "heldout"}
        for row in heldout
    ]
    manifest = {
        "schema": PROMPT_DISTILL_SCHEMA,
        "name": spec.name,
        "status": "complete",
        "teacher": spec.teacher,
        "student_model": spec.student_model,
        "judge": spec.judge,
        "seed": spec.seed,
        "provider_egress_notice": provider_egress_notice(teacher),
        "system_prompt_sha256": text_digest(system),
        "system_prompt_stripped": True,
        "heldout_built_first": True,
        "total_prompts": len(heldout) + len(training),
        "duplicates_removed": repeats,
        "heldout_count": len(heldout),
        "train_prompts": len(training),
        "accepted": len(rows),
        "rejected": len(left),
        "rejection_reasons": reasons,
        "judge_unread": unread(why for _, why in left),
        "mask_pii": spec.mask_pii,
        "pii_redactions": pipe.redactions,
        "finished": now(),
    }
    if not rows:
        atomic_write_json(out / "manifest.json", {**manifest, "status": "empty"}, mode=0o644)
        raise DataRefusal(
            f"none of the {len(training)} training prompts gave a row "
            f"(rejection_reasons={reasons}); no rows were written."
        )
    contents = {
        "train_no_sysprompt": rows,
        "heldout_prompts": held,
        "distill_recipe": _recipe(spec, out / names["train_no_sysprompt"], out / "run"),
        "eval_plan": _eval_plan(spec, out, system, rubric, len(held)),
    }
    return write_bundle(out, manifest, {k: (names[k], val) for k, val in contents.items()})


def bake_target(model_dir: str | Path, residual_prompt: str | None) -> tuple[Path, str]:
    prompt = text_or_file(residual_prompt, "--residual-prompt")
    if not prompt:
        raise ActuatorRefusal("--bake-template needs --residual-prompt TEXT (or @FILE) to write.")
    folder = Path(model_dir).expanduser()
    if not (folder / "tokenizer_config.json").is_file():
        raise ActuatorRefusal(
            f"{folder} is not an exported model folder (it holds no tokenizer_config.json)."
        )
    return folder, prompt


def _used_template(templates: Sequence[Any], config: Path) -> dict[str, Any]:
    usable_entries = [
        entry
        for entry in templates
        if isinstance(entry, dict) and isinstance(entry.get("template"), str)
    ]
    if not usable_entries:
        raise ActuatorRefusal(
            f"List-form chat_template in {config} contains no string template entries."
        )
    return next(
        (entry for entry in usable_entries if entry.get("name") == "default"), usable_entries[0]
    )


def _render_both(
    template: str, prompt: str, config: Mapping[str, Any], file: Path
) -> tuple[bool | None, str | None]:
    try:
        import jinja2
    except ImportError:
        return None, None

    def refuse(message: str) -> None:
        raise jinja2.TemplateError(message)

    def token(name: str) -> str:
        held = config.get(name)
        return str(held.get("content") or "") if isinstance(held, Mapping) else str(held or "")

    environment = jinja2.Environment(autoescape=False)
    environment.globals.update(
        raise_exception=refuse, strftime_now=lambda form: datetime.now(UTC).strftime(form)
    )
    given = {"add_generation_prompt": True, **{k: token(k) for k in ("bos_token", "eos_token")}}
    own = {"role": "system", "content": "__ACTUATOR_OVERRIDE_SYSTEM__"}
    user = {"role": "user", "content": "Hello"}
    try:
        render = environment.from_string(template).render
        plain = render(messages=[user], **given)
        overridden = render(messages=[own, user], **given)
    except (jinja2.TemplateError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ActuatorRefusal(
            f"Baked chat_template verification failed for {file}: {exc}"
        ) from None
    return prompt in plain and own["content"] in overridden and prompt not in overridden, plain


def bake_system_prompt_into_chat_template(folder: Path, prompt: str) -> dict[str, Any]:
    """Bake ``prompt`` as default system turn in ``folder``'s chat template, with backup."""
    config_file = folder / "tokenizer_config.json"
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ActuatorRefusal(f"Could not parse {config_file}: {exc}") from None
    if not isinstance(config, dict):
        raise ActuatorRefusal(f"{config_file} must contain a JSON object.")
    turn = f"[{{'role': 'system', 'content': {json.dumps(prompt, ensure_ascii=False)}}}]"
    default = (
        f"{_BAKED_START}\n{{%- if messages and messages[0]['role'] != 'system' -%}}\n"
        f"{{%- set messages = {turn} + messages -%}}\n{{%- endif -%}}\n{_BAKED_END}\n"
    )

    def baked(template: str) -> str:
        rest = _BAKED.sub("", template)
        return default + (rest if rest.strip() else _CHATML)

    file = config_file
    held = config.get("chat_template")
    if held is None and (folder / "chat_template.jinja").is_file():
        file = folder / "chat_template.jinja"
        try:
            template = written = baked(file.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise ActuatorRefusal(f"Could not decode {file}: {exc}") from None
    elif isinstance(held, list):
        used = _used_template(held, config_file)
        template = used["template"] = baked(used["template"])
    elif held is None or isinstance(held, str):
        template = config["chat_template"] = baked(held or "")
    else:
        raise ActuatorRefusal(
            f"Unsupported chat_template type in {config_file}: {type(held).__name__}"
        )
    if file == config_file:
        written = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    renders, sample = _render_both(template, prompt, config, file)
    if renders is False:
        raise ActuatorRefusal(
            f"Baked chat_template round-trip verification failed for {file}. Original {file.name} "
            "was not modified."
        )
    backup = folder / f"{file.name}.bak"
    if not backup.exists():
        shutil.copyfile(file, backup)
    atomic_write_text(file, written, mode=0o644)
    return {
        "model_dir": str(folder),
        "tokenizer_config_path": str(file),
        "chat_template_file": file.name,
        "backup_path": str(backup),
        "residual_prompt": prompt,
        "verified": True,
        "jinja2_roundtrip": renders,
        "sample_rendered": sample,
    }
