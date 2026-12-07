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


def _recipe_kind(
    name: str,
    model: str,
    dataset: Path,
    kind: str,
    *,
    engine: str = "trl",
    reward: str | None = None,
    enable_thinking: bool | None = None,
):
    from actuator.recipes.schema import parse_recipe

    transform = {"kind": kind, "dataset": str(dataset)}
    if reward is not None:
        transform["reward"] = reward
    training: dict = {"engine": engine}
    if enable_thinking is not None:
        training["enable_thinking"] = enable_thinking
    return parse_recipe(
        {
            "run": {"id": name},
            "model": model,
            "transform": transform,
            "budget": {"steps": 1},
            "training": training,
            "lora": {},
            "preserve": [],
        }
    )


def _split_kind(tmp_path: Path, name: str, rows: list[dict], kind: str) -> Path:
    from actuator.data.rows import split, validate, write_split

    source = tmp_path / f"{name}.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    read = validate(source, prefer=kind)
    cut = split(read.rows, shape=read.shape, seed=0, dev=0.0, unseen=0.1)
    write_split(read, cut, tmp_path / name, source=str(source), seed=0, fractions={})
    return tmp_path / name / "train.jsonl"


def test_preference_kto_orpo_and_grpo_frame_text_prompts_and_respect_markup(tmp_path) -> None:
    """DPO, ORPO, KTO (paired and unpaired), and GRPO frame text prompts through the model's chat
    template on TRL engines, honor enable_thinking when answers hold no reasoning, and keep rows
    whose prompts already carry the template's markup as written."""
    pytest.importorskip("datasets")
    from actuator.adapters.trl import appliance
    from actuator.adapters.trl.preview import masked_tokens
    from actuator.recipes import pipeline
    from transformers import AutoTokenizer

    model = _model(tmp_path / "smol", header=True)
    pref_rows = [
        {"prompt": f"question {i}", "chosen": f"good {i}", "rejected": f"bad {i}"}
        for i in range(40)
    ]
    kto_rows = [
        {"prompt": f"question {i}", "completion": f"reply {i}", "label": i % 2 == 0}
        for i in range(40)
    ]
    grpo_rows = [{"prompt": f"solve {i}", "answer": str(i)} for i in range(40)]

    for kind, rows in (
        ("dpo", pref_rows),
        ("orpo", pref_rows),
        ("kto", kto_rows),
        ("kto", pref_rows),
        ("reward", pref_rows),
    ):
        tag = f"{kind}-{'unpaired' if 'label' in rows[0] else 'paired'}"
        train = _split_kind(tmp_path, tag, rows, kind)
        recipe = _recipe_kind(tag, model, train, kind)
        assert appliance.frames_as_chat(recipe) is True
        assert appliance.thinking_setting(recipe) is False
        ds = appliance.load_dataset_for(recipe)
        assert ds[0]["prompt"][0]["role"] == "user"
        assert ds[0].get("chat_template_kwargs") == {"enable_thinking": False}
        if "chosen" in ds.column_names:
            assert ds[0]["chosen"][0]["role"] == "assistant"
            assert ds[0]["rejected"][0]["role"] == "assistant"
        else:
            assert ds[0]["completion"][0]["role"] == "assistant"
            assert isinstance(ds[0]["label"], bool)
        plan = pipeline._framed_heldout_plan(recipe)
        assert plan is not None
        assert plan["rows"][0]["prompt"][0]["role"] == "user"
        assert plan["rows"][0].get("chat_template_kwargs") == {"enable_thinking": False}

    # GRPO frames prompt-only rows as user turns while preserving extra reward columns; schema
    # defaults GRPO enable_thinking to False and honors explicit True when requested.
    grpo_train = _split_kind(tmp_path, "grpo-plain", grpo_rows, "grpo")
    grpo_recipe = _recipe_kind("grpo-plain", model, grpo_train, "grpo", reward="trl:accuracy")
    assert appliance.frames_as_chat(grpo_recipe) is True
    assert appliance.thinking_setting(grpo_recipe) is False
    grpo_reason = _recipe_kind(
        "grpo-reason", model, grpo_train, "grpo", reward="trl:accuracy", enable_thinking=True
    )
    assert appliance.thinking_setting(grpo_reason) is True
    grpo_ds = appliance.load_dataset_for(grpo_recipe)
    assert grpo_ds[0]["prompt"] == [{"role": "user", "content": grpo_ds[0]["prompt"][0]["content"]}]
    assert "answer" in grpo_ds.column_names
    grpo_plan = pipeline._framed_heldout_plan(grpo_recipe)
    assert grpo_plan is not None and grpo_plan["rows"][0]["prompt"][0]["role"] == "user"

    # Pre-templated preference & GRPO prompts train and are judged as written without double-wrap.
    pref_written = [
        {
            "prompt": f"<|im_start|>user\nquestion {i}<|im_end|>\n<|im_start|>assistant\n",
            "chosen": f"good {i}",
            "rejected": f"bad {i}",
        }
        for i in range(40)
    ]
    written_train = _split_kind(tmp_path, "dpo-written", pref_written, "dpo")
    written_recipe = _recipe_kind("dpo-written", model, written_train, "dpo")
    assert appliance.frames_as_chat(written_recipe) is False
    written_ds = appliance.load_dataset_for(written_recipe)
    assert isinstance(written_ds[0]["prompt"], str)
    assert written_ds[0]["prompt"].startswith("<|im_start|>user\n")
    written_plan = pipeline._framed_heldout_plan(written_recipe)
    assert written_plan is not None and isinstance(written_plan["rows"][0]["prompt"], str)

    # Preview frames plain preference / prompt-only rows and leaves pre-templated prompts raw.
    tokenizer = AutoTokenizer.from_pretrained(model)
    pref_preview = masked_tokens(pref_rows[0], "preference", tokenizer, "dpo")
    assert any("<|im_start|>" in tok["text"] for tok in pref_preview["tokens"])
    grpo_preview = masked_tokens(grpo_rows[0], "prompt-only", tokenizer, "grpo")
    assert any("<|im_start|>" in tok["text"] for tok in grpo_preview["tokens"])
    raw_preview = masked_tokens(pref_written[0], "preference", tokenizer, "dpo")
    joined = "".join(tok["text"] for tok in raw_preview["tokens"])
    assert joined.count("<|im_start|>user") == 1


def test_mac_engine_does_not_double_wrap_pre_templated_prompts(tmp_path) -> None:
    """Mac SFT writes pre-templated prompts as raw text rows (TextDataset) instead of wrapping
    them inside messages a second time, and keeps held-out prompts unwrapped; Mac DPO/ORPO/GRPO
    refuses pre-templated prompts in favour of training.engine: trl."""
    pytest.importorskip("datasets")
    from actuator.adapters import mlx as mlx_adapter
    from actuator.adapters.trl import appliance
    from actuator.data.rows import validate
    from actuator.recipes import pipeline

    model = _model(tmp_path / "mac-model")
    written = [
        {
            "prompt": f"<|im_start|>user\nquestion {i}<|im_end|>\n<|im_start|>assistant\n",
            "completion": f"answer {i}",
        }
        for i in range(40)
    ]
    train = _split(tmp_path, "mac-written", written)
    recipe = _recipe("mac-written", model, train, "mlx")
    assert appliance._kept_as_written(recipe) is True
    assert appliance.trained_as_chat(recipe) is False

    out_jsonl = tmp_path / "mlx-train.jsonl"
    mlx_adapter._write_rows(
        out_jsonl,
        validate(train, prefer="sft"),
        "sft",
        as_written=lambda p: appliance.as_written(recipe, p),
    )
    first = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert "text" in first and "messages" not in first
    assert first["text"].count("<|im_start|>user") == 1

    plan = pipeline._framed_heldout_plan(recipe)
    assert plan is not None
    assert isinstance(plan["rows"][0]["prompt"], str)
    assert plan["rows"][0]["prompt"].count("<|im_start|>user") == 1

    # Preference prompts already holding chat markup cannot avoid double-wrapping in mlx-lm-lora.
    pref_written = [
        {
            "prompt": f"<|im_start|>user\nquestion {i}<|im_end|>\n<|im_start|>assistant\n",
            "chosen": f"good {i}",
            "rejected": f"bad {i}",
        }
        for i in range(40)
    ]
    dpo_train = _split_kind(tmp_path, "mac-dpo-written", pref_written, "dpo")
    dpo_recipe = _recipe_kind("mac-dpo-written", model, dpo_train, "dpo", engine="mlx")
    assert appliance._kept_as_written(dpo_recipe) is True
    assert appliance.trained_as_chat(dpo_recipe) is False


def test_reasoning_scan_streams_exits_early_and_detects_custom_markers(tmp_path) -> None:
    """Streaming reasoning scan exits immediately on first reasoning hit without exhausting the
    stream, detects inline tags, custom delimiters, explicit reasoning fields, preference answers,
    and scans large plain datasets quickly."""
    import time

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from actuator.adapters.trl import appliance

    vocab = {"<unk>": 0, "\n": 1, **{chr(32 + i): i + 2 for i in range(95)}}
    raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>")
    tok.add_special_tokens(
        {"eos_token": "<|im_end|>", "additional_special_tokens": ["<|im_start|>"]}
    )
    tok.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        "{% if m.role == 'assistant' %}"
        "{% if m.reasoning_content is defined and m.reasoning_content %}"
        "[THINK]{{ m.reasoning_content }}[/THINK]{{ m.content }}"
        "{% elif '[THINK]' in m.content and '[/THINK]' in m.content %}"
        "{{ m.content }}"
        "{% else %}[THINK][/THINK]{{ m.content }}{% endif %}"
        "{% else %}{{ m.content }}{% endif %}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and enable_thinking is false %}[THINK][/THINK]"
        "{% endif %}{% endif %}"
    )
    model_dir = tmp_path / "custom-reason"
    tok.save_pretrained(model_dir)
    loaded = AutoTokenizer.from_pretrained(model_dir)

    # 1. Early exit on row 0 never pulls remaining rows from the generator.
    consumed = 0

    def stream_with_early_hit():
        nonlocal consumed
        for i in range(50_000):
            consumed += 1
            if i == 0:
                yield {
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "[THINK]step[/THINK]42"},
                    ]
                }
            else:
                yield {
                    "messages": [
                        {"role": "user", "content": f"q {i}"},
                        {"role": "assistant", "content": f"plain {i}"},
                    ]
                }

    has_chat, has_reasoning = appliance._scan_chat_reasoning(loaded, stream_with_early_hit())
    assert has_chat is True and has_reasoning is True
    assert consumed == 1

    # 2. Explicit reasoning_content field in a preference row is detected.
    pref_reason = [
        {
            "prompt": [{"role": "user", "content": "q"}],
            "chosen": [
                {"role": "assistant", "reasoning_content": "thought", "content": "good"}
            ],
            "rejected": [{"role": "assistant", "content": "bad"}],
        }
    ]
    assert appliance._holds_reasoning(loaded, pref_reason) is True

    # 3. 10,000 plain rows scan in well under 0.5s with pre-filtering (no per-row Jinja cost).
    plain_10k = (
        {
            "messages": [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"plain answer {i}"},
            ]
        }
        for i in range(10_000)
    )
    t0 = time.perf_counter()
    has_chat, has_reasoning = appliance._scan_chat_reasoning(loaded, plain_10k)
    elapsed = time.perf_counter() - t0
    assert has_chat is True and has_reasoning is False
    assert elapsed < 0.5, f"10k plain scan took {elapsed:.3f}s (expected <0.5s)"


def test_reasoning_markers_qwen3_style_late_row_utf8_and_budget(tmp_path, monkeypatch) -> None:
    """Qwen3-style closing-tag templates with superstring literals, >16 tool literals, and UTF-8
    strings discover reasoning markers cleanly, detect late reasoning past sample_rows and past
    >64 prose/kwargs rows, handle startswith templates with >16 literals, and defer marker
    discovery on short (<=sample_rows) calls."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from actuator.adapters.trl import appliance

    def _build_tok(name: str, template: str):
        vocab = {"<unk>": 0, "\n": 1, **{chr(32 + i): i + 2 for i in range(95)}}
        raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>")
        tok.add_special_tokens(
            {"eos_token": "<|im_end|>", "additional_special_tokens": ["<|im_start|>"]}
        )
        tok.chat_template = template
        folder = tmp_path / name
        tok.save_pretrained(folder)
        return AutoTokenizer.from_pretrained(folder)

    tool_noise = "".join(f"{{% if '<tool_{i}>' in m.content %}}{{% endif %}}" for i in range(20))
    qwen3_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        + tool_noise
        + "{% if '思考: café' in m.content %}{% endif %}"
        + "{% if m.role == 'assistant' %}"
        + "{% set content = m.content %}"
        + "{% set reasoning_content = '' %}"
        + "{% if '</think>' in content %}"
        + "{% set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}"
        + "{% set content = content.split('</think>')[-1].lstrip('\\n') %}"
        + "{% endif %}"
        + "{% if reasoning_content %}{{ '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}"
        + "{% else %}{{ '<think>\\n\\n</think>\\n\\n' + content }}{% endif %}"
        + "{% else %}{{ m.content }}{% endif %}<|im_end|>\n{% endfor %}"
    )
    qwen3_tok = _build_tok("qwen3-style", qwen3_template)

    # Non-ASCII UTF-8 literals survive lexing without latin-1 mojibake.
    extracted = appliance._template_string_literals(qwen3_template)
    assert "思考: café" in extracted
    assert "</think>" in extracted

    # Qwen3-style closing tag discovered despite superstrings (`\n</think>\n\n`, `<think>\n\n</think>\n\n`)
    # and >16 tool-calling literals; row index 20 (> sample_rows=16) is detected.
    assert appliance._reasoning_markers(qwen3_tok) == ("</think>",)
    rows_at_20 = [
        {
            "messages": [
                {"role": "user", "content": f"q {i}"},
                {
                    "role": "assistant",
                    "content": "<think>\nstep\n</think>\n\n42" if i == 20 else f"plain {i}",
                },
            ]
        }
        for i in range(25)
    ]
    assert appliance._scan_chat_reasoning(qwen3_tok, rows_at_20) == (True, True)

    # No silent false-negative cutoff after >64 rows carrying chat_template_kwargs or
    # non-triggering prose mentioning `</think>` at index 0.
    noisy_rows = []
    for i in range(175):
        if i == 170:
            content = "<think>\nreal thought\n</think>\n\nanswer"
            extra = {}
        elif i < 90:
            content = f"plain answer {i}"
            extra = {"chat_template_kwargs": {"style": "concise"}}
        else:
            content = "</think> prose with empty prefix before closing tag"
            extra = {}
        noisy_rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"q {i}"},
                    {"role": "assistant", "content": content},
                ],
                **extra,
            }
        )
    assert appliance._scan_chat_reasoning(qwen3_tok, noisy_rows) == (True, True)

    # Startswith + closing tag template with >16 non-alnum literals (e.g. 20 tool tags).
    startswith_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        + tool_noise
        + "{% if m.role == 'assistant' %}"
        + "{% if m.content.startswith('<reason>') and '</reason>' in m.content %}"
        + "{{ m.content }}"
        + "{% else %}{{ '<reason></reason>' + m.content }}{% endif %}"
        + "{% else %}{{ m.content }}{% endif %}<|im_end|>\n{% endfor %}"
    )
    sw_tok = _build_tok("startswith-style", startswith_template)
    assert "<reason>" in (appliance._reasoning_markers(sw_tok) or ())
    sw_rows = [
        {
            "messages": [
                {"role": "user", "content": f"q {i}"},
                {
                    "role": "assistant",
                    "content": "<reason>chain</reason>done" if i == 20 else f"plain {i}",
                },
            ]
        }
        for i in range(25)
    ]
    assert appliance._scan_chat_reasoning(sw_tok, sw_rows) == (True, True)

    # Single-row calls (e.g. preview.py) stay within sample_rows and never invoke _reasoning_markers.
    calls = 0
    orig = appliance._reasoning_markers

    def spy(tok):
        nonlocal calls
        calls += 1
        return orig(tok)

    monkeypatch.setattr(appliance, "_reasoning_markers", spy)
    one_row = [
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        }
    ]
    assert appliance._holds_reasoning(qwen3_tok, one_row) is False
    assert calls == 0


def test_images_detects_unsplit_local_jsonl_and_json_vision_datasets(tmp_path) -> None:
    """_images(recipe) returns True on unsplit local JSONL and JSON vision datasets (--no-eval or
    <30 rows) and False when image columns are absent or empty."""
    from actuator.adapters.trl import appliance

    model = _model(tmp_path / "vision-model")

    jsonl_msgs = tmp_path / "vision_msgs.jsonl"
    jsonl_msgs.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "What is shown?"},
                    {"role": "assistant", "content": "A cat."},
                ],
                "images": ["cat.png"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert appliance._images(_recipe("v-jsonl-msgs", model, jsonl_msgs, "trl", check=False)) is True

    jsonl_pc = tmp_path / "vision_pc.jsonl"
    jsonl_pc.write_text(
        json.dumps({"prompt": "Describe", "completion": "A dog.", "image": "dog.png"}) + "\n",
        encoding="utf-8",
    )
    assert appliance._images(_recipe("v-jsonl-pc", model, jsonl_pc, "trl", check=False)) is True

    json_arr = tmp_path / "vision_arr.json"
    json_arr.write_text(
        json.dumps([{"instruction": "Describe", "output": "A bird.", "images": ["bird.png"]}]),
        encoding="utf-8",
    )
    assert appliance._images(_recipe("v-json-arr", model, json_arr, "trl", check=False)) is True

    no_img = tmp_path / "plain.jsonl"
    no_img.write_text(
        json.dumps({"prompt": "Hi", "completion": "Hello", "images": []}) + "\n",
        encoding="utf-8",
    )
    assert appliance._images(_recipe("v-empty", model, no_img, "trl", check=False)) is False
