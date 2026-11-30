"""``actuator chat`` and ``actuator export``: the trained model, used and handed on."""

from __future__ import annotations

import dataclasses
import io
import json
import struct
import sys
from pathlib import Path

import pytest

from actuator.cli._main import EXIT_OK, EXIT_REFUSED, main

ROOT = Path(__file__).resolve().parents[2]


def test_export_publishes_only_a_gguf_the_seam_validated(tmp_path: Path) -> None:
    """Consumer: the web app's export screen (the Job API's export job runs this
    command), and ``actuator push``, which uploads ``--out`` as it is. Failure: the
    converter run on another model or type than asked, a file that is not a GGUF
    published as done, or a file in ``--out`` naming a folder of this computer, which
    push would publish. The converters are stubs with
    llama.cpp's command line (no converter is installed here), at ``--quant f16``, the
    converter's own output (the default, q4_k_m, needs a real llama-quantize after it)."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    calls = tmp_path / "calls.jsonl"

    def converter(name: str, payload: bytes) -> str:
        path = tmp_path / name
        path.write_text(
            f"import json, sys\nargs = sys.argv[1:]\nopen({str(calls)!r}, 'a').write("
            f"json.dumps(args) + '\\n')\nopen(args[args.index('--outfile') + 1], 'wb')"
            f".write({payload!r})\n"
        )
        return str(path)

    export = ["export", "--gguf", str(model), "--quant", "f16", "--converter"]
    good = converter("good.py", b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
    out = tmp_path / "out"
    assert main([*export, good, "--out", str(out)]) == EXIT_OK
    args = json.loads(calls.read_text())
    assert args[0] == str(model) and args[-2:] == ["--outtype", "f16"]
    assert (out / "model.gguf").read_bytes()[:4] == b"GGUF"
    assert "FROM ./model.gguf" in (out / "Modelfile").read_text()
    here = str(tmp_path).encode()  # in every path the export was given
    assert not [path for path in out.rglob("*") if path.is_file() and here in path.read_bytes()]

    bad = converter("bad.py", b"not a model")
    out = tmp_path / "refused"
    assert main([*export, bad, "--out", str(out)]) == EXIT_REFUSED
    assert not (out / "model.gguf").exists()


@pytest.mark.trl
def test_chat_answers_with_the_artifact_it_was_given(tmp_path: Path, monkeypatch, capsys) -> None:
    """Consumer: a web app user chatting with their model (the Job API's ``POST /v0/chat``
    runs ``chat --json``). Failure: a reply from another model than the one asked for,
    the original say. Oracle: the appliance's own ``generate_with`` with the chat
    template, on the trained export, gives the same reply; on the original, another. Chat is
    asked for greedy decoding at the oracle's length (``--temperature 0 --max-tokens``), since
    by default it generates with the model's own settings, which may sample. The
    oracle generates on the device ``chat``'s pipeline takes, read off a pipeline of the same
    export (transformers 5.15.1 ``pipelines/base.py:820-849``: the first accelerator, else the
    CPU), so a Mac, a CUDA host and a CPU-only host compare on one device."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    from actuator.adapters.trl.appliance import generate_with
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack

    longest = 256
    monkeypatch.chdir(ROOT)
    run = tmp_path / "run"
    assert main(["run", "recipes/examples/guard-sft.yaml", "--out", str(run)]) == EXIT_OK
    pack = load_pack("format-invariants")
    one = dataclasses.replace(pack, prompts=pack.prompts[:1])
    question = {"messages": [{"role": "user", "content": one.prompts[0].text}]}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(question)))
    capsys.readouterr()
    greedy = ["--temperature", "0", "--max-tokens", str(longest)]
    assert main(["chat", str(run / "export-native"), "--json", *greedy]) == EXIT_OK
    reply = json.loads(capsys.readouterr().out)["message"]

    device = pipeline("text-generation", model=str(run / "export-native")).device

    def appliance(model_dir: Path | str) -> str:
        model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
        profile = RuntimeProfile(
            engine_version="test",
            device=device.type,
            dtype="float32",
            max_new_tokens=longest,
            apply_chat_template=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return generate_with(model, tokenizer, {pack.name: one}, profile=profile)[pack.name][0]

    assert reply == {"role": "assistant", "content": appliance(run / "export-native")}
    original = snapshot_download(  # the revision guard-sft.yaml trains from
        "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        revision="4b10ebee6e13a2669155516652960f50984399fd",
        local_files_only=True,
    )
    assert reply["content"] != appliance(original)
