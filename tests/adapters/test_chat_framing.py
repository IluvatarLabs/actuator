"""How a run reads its own text rows before it trains: every run's rows, whatever their size, and
text prompts written with the model's own chat markup trained and judged as written."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

THINKING_OFF = (
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)


SYSTEM_SWITCH = (
    "<|im_start|>system\n{% if enable_thinking is defined and enable_thinking is false %}"
    "/no_think{% else %}/think{% endif %}<|im_end|>\n"
)
"""SmolLM3's shape: the thinking switch read into a system header written before every chat."""


def _model(folder: Path, *, thinking: bool = False, header: bool = False) -> str:
    """A tokenizer folder (no weights) whose chat template writes ChatML's special tokens and,
    with ``thinking``, Qwen3's thinking switch, with ``header``, SmolLM3's."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "\n": 1, **{chr(32 + i): i + 2 for i in range(95)}}
    raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>")
    tokenizer.add_special_tokens(
        {"eos_token": "<|im_end|>", "additional_special_tokens": ["<|im_start|>"]}
    )
    block = "{% if m.role == 'assistant' %}<think>\n\n</think>\n\n{% endif %}" if thinking else ""
    tokenizer.chat_template = (
        (SYSTEM_SWITCH if header else "")
        + "{% for m in messages %}<|im_start|>{{ m.role }}\n" + block + "{{ m.content }}<|im_end|>\n"
        "{% endfor %}"
        + (THINKING_OFF if thinking else "{% if add_generation_prompt %}<|im_start|>assistant\n"
           "{% endif %}")
    )
    tokenizer.save_pretrained(folder)
    return str(folder)


def _recipe(name: str, model: str, dataset: Path, engine: str, *, check: bool = True):
    from actuator.recipes.schema import parse_recipe

    return parse_recipe(
        {
            "run": {"id": name},
            "model": model,
            "transform": {"kind": "sft", "dataset": str(dataset)},
            "budget": {"steps": 1},
            "training": {"engine": engine},
            "lora": {},
            "preserve": [{"probe": "heldout", "setpoint": "no-regression"}] if check else [],
        }
    )


def _split(tmp_path: Path, name: str, rows: list[dict], *, held: bool = True) -> Path:
    from actuator.data.rows import split, validate, write_split

    source = tmp_path / f"{name}.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    read = validate(source, prefer="sft")
    cut = (
        split(read.rows, shape=read.shape, seed=0, dev=0.0, unseen=0.1)
        if held
        else {"train": list(range(len(rows))), "unseen": []}
    )
    write_split(read, cut, tmp_path / name, source=str(source), seed=0, fractions={})
    return tmp_path / name / "train.jsonl"


def test_a_run_that_holds_nothing_back_reads_its_own_rows(tmp_path) -> None:
    """Consumer: a run of fewer than 30 examples, whose split (the Mac engine always trains from
    one) holds an empty unseen part, and a run whose file was not split at all. Failures: the
    empty part refused when the run's rows were read for its thinking setting, so on a Mac every
    such run ended with an error after training; and a run whose file was not split kept the
    template's default thinking where a larger run of the same rows asked with it off."""
    pytest.importorskip("datasets")
    from actuator.adapters.trl import appliance

    model = _model(tmp_path / "model", thinking=True)
    rows = [{"prompt": f"question {i}", "completion": f"answer {i}"} for i in range(12)]
    train = _split(tmp_path, "small", rows, held=False)
    for engine in ("mlx", "trl"):
        assert appliance.thinking_setting(_recipe(engine, model, train, engine)) is False
    unsplit = _recipe("unsplit", model, tmp_path / "small.jsonl", "trl", check=False)
    assert appliance.thinking_setting(unsplit) is False


def test_a_csv_file_the_run_trains_on_is_read_as_csv(tmp_path) -> None:
    """Consumer: a newcomer whose examples are a CSV file, trained with ``--no-eval`` (or too few
    to hold some back), so the run trains on the file itself. Failure: the file read as JSON
    Lines before training, so the run ended in an internal error."""
    pytest.importorskip("datasets")
    from actuator.adapters.trl import appliance

    model = _model(tmp_path / "model", thinking=True)
    rows = [{"prompt": f"question {i}", "completion": f"answer {i}"} for i in range(12)]
    lines = tmp_path / "examples.jsonl"
    lines.write_text("".join(json.dumps(row) + "\n" for row in rows))
    table = tmp_path / "examples.csv"
    table.write_text("prompt,completion\n" + "".join(f"question {i},answer {i}\n" for i in range(12)))
    given = _recipe("csv", model, table, "trl", check=False)
    assert appliance._images(given) is False
    assert appliance.thinking_setting(given) is False
    trained = list(appliance.load_dataset_for(given))
    assert trained == list(appliance.load_dataset_for(_recipe("jsonl", model, lines, "trl")))


def test_rows_holding_the_templates_markup_train_and_are_judged_as_written(tmp_path) -> None:
    """Consumer: a person whose prompts were written with the model's chat markup already in
    them. Failure: each such prompt put in a user turn again, so the model was trained and judged
    on ``<|im_start|>user\\n<|im_start|>user ...``, a form it is never asked in, with nothing
    said."""
    pytest.importorskip("datasets")
    from actuator.adapters.trl import appliance
    from actuator.eval import heldout

    model = _model(tmp_path / "model")

    def given(name: str, prompts: list[str]) -> tuple[list, list]:
        rows = [{"prompt": p, "completion": f"answer {i}"} for i, p in enumerate(prompts)]
        recipe = _recipe(name, model, _split(tmp_path, name, rows), "trl")
        return list(appliance.load_dataset_for(recipe)), heldout.plan(recipe)["rows"]

    written = [f"<|im_start|>user\nquestion {i}<|im_end|>\n<|im_start|>assistant\n" for i in range(40)]
    trained, judged = given("written", written)
    assert all(row["prompt"] in written for row in trained + judged)

    trained, judged = given("plain", [f"question {i}" for i in range(40)])
    assert all(row["prompt"][0]["role"] == "user" for row in trained + judged)

    # A prompt that names the markup in its words was not written with it: a chat, as the rest.
    prose = [f"What does <|im_start|> do in ChatML? ({i})" for i in range(40)]
    trained, judged = given("prose", prose)
    assert all(row["prompt"][0]["role"] == "user" for row in trained + judged)


def test_training_and_the_check_give_the_model_one_sequence(tmp_path) -> None:
    """Consumer: a person training a model whose chat template reads the thinking switch.
    Failure: a template that writes something else with thinking off (SmolLM3's system header)
    trained at its default while the check and chat asked with thinking off, so the model was
    trained on one framing and judged and chatted on another. A Qwen3-shaped template trains its
    whole answer turn at the default, which is the sequence the check scores."""
    pytest.importorskip("datasets")
    from transformers import AutoTokenizer

    from actuator.adapters.trl import appliance
    from actuator.adapters.trl.measure import encode
    from actuator.eval import heldout

    rows = [{"prompt": f"question {i}", "completion": f"answer {i}"} for i in range(40)]
    for name, shape, told in (
        ("qwen3", {"thinking": True}, None),
        ("smol", {"header": True}, {"enable_thinking": False}),
    ):
        model = _model(tmp_path / name, **shape)
        recipe = _recipe(name, model, _split(tmp_path, name, rows), "trl")
        assert appliance.load_dataset_for(recipe)[0].get("chat_template_kwargs") == told
        judged = heldout.plan(recipe)["rows"][0]
        tokenizer = AutoTokenizer.from_pretrained(model)
        trained = tokenizer.apply_chat_template(
            judged["prompt"] + judged["completion"], return_dict=True, **(told or {})
        )["input_ids"]
        scored, _ = encode(
            tokenizer, judged["prompt"], judged["completion"], None,
            template=judged.get("chat_template_kwargs"),
        )
        assert trained == scored
