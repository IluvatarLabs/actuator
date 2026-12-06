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


def _make_tiny_base_and_adapter_run(
    tmp_path: Path, *, blocked: bool = False, hub_model_label: str = "org/tiny-model"
) -> tuple[Path, Path, Path]:
    """Create a real tiny causal LM base model and a run dir holding its PEFT LoRA adapter."""
    import peft
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from actuator.actuators.export import inspect_artifact
    from actuator.audit.receipt import write_receipt

    torch.manual_seed(0)
    base_dir = tmp_path / "base"
    cfg = GPT2Config(
        vocab_size=32,
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    base = GPT2LMHeadModel(cfg)
    base.save_pretrained(base_dir)

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        **{chr(97 + i): i + 4 for i in range(26)},
        " ": 30,
        ":": 31,
    }
    raw_tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tok.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}assistant:"
    tok.save_pretrained(base_dir)

    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
        task_type="CAUSAL_LM",
    )
    peft_model = peft.get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(1.5)

    run_dir = tmp_path / ("blocked-run" if blocked else "passed-run")
    adp_dir = run_dir / ("adapter" if blocked else "export-adapter")
    adp_dir.mkdir(parents=True)
    peft_model.save_pretrained(adp_dir)
    # Point adapter_config.json at the real local base_dir.
    adp_cfg_path = adp_dir / "adapter_config.json"
    adp_cfg = json.loads(adp_cfg_path.read_text(encoding="utf-8"))
    adp_cfg["base_model_name_or_path"] = str(base_dir)
    adp_cfg_path.write_text(json.dumps(adp_cfg), encoding="utf-8")
    tok.save_pretrained(adp_dir)

    artifact = inspect_artifact(adp_dir, format_name="adapter")
    if blocked:
        export_block = {
            "performed": False,
            "formats": [],
            "certified": False,
            "blocked": True,
            "kept": artifact.as_dict(),
        }
        gate = {
            "status": "regressed",
            "verdict": "regressed",
            "certified": False,
            "blocks_export": True,
            "reason": "Held-out regressed.",
            "checks": [{"probe": "heldout", "verdict": "regressed"}],
            "alpha": 0.05,
        }
    else:
        export_block = {
            "performed": True,
            "formats": ["adapter"],
            "certified": True,
            "blocked": False,
            **artifact.as_dict(),
        }
        gate = {
            "status": "certified",
            "verdict": "improved",
            "certified": True,
            "blocks_export": False,
            "reason": "Held-out improved.",
            "checks": [{"probe": "heldout", "verdict": "held"}],
            "alpha": 0.05,
        }

    receipt = {
        "schema": "actuator.receipt/v1",
        "run": {"id": run_dir.name, "model": hub_model_label, "transform": "sft", "seed": 0},
        "provenance": {
            "original_sources": {"model": {"declared": str(base_dir), "effective": str(base_dir)}}
        },
        "preserved": [],
        "ship_gate": gate,
        "export": export_block,
        "flow": [],
        "traded": {"wall_clock_seconds": 1.0, "measured": False, "knobs": [], "verbs_applied": {}},
        "training": {"steps": 2, "max_steps": 2},
        "evidence": [],
    }
    write_receipt(run_dir, receipt)
    return base_dir, run_dir, adp_dir


def test_chat_and_compare_work_on_export_adapter_and_bare_run_dir(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    base_dir, run_dir, adp_dir = _make_tiny_base_and_adapter_run(tmp_path)

    question = {"messages": [{"role": "user", "content": "hi"}]}
    # 1. Direct export-adapter/ chat
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(question)))
    capsys.readouterr()
    assert main(["chat", str(adp_dir), "--json", "--temperature", "0", "--max-tokens", "6"]) == EXIT_OK
    single = json.loads(capsys.readouterr().out)
    assert single["message"]["role"] == "assistant"

    # 2. Bare <run> dir with --compare (uses shared single-base adapter toggle)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(question)))
    capsys.readouterr()
    assert main(["chat", str(run_dir), "--compare", "--json", "--max-tokens", "6"]) == EXIT_OK
    compared = json.loads(capsys.readouterr().out)
    assert compared["message"] == single["message"]
    assert compared["compared"]["model"] == str(base_dir)
    assert compared["compared"]["message"]["content"] != compared["message"]["content"]


def test_adapter_base_and_model_config_split_pinned_hub_sha(tmp_path: Path, monkeypatch) -> None:
    from transformers import AutoConfig

    from actuator.adapters.inference.transformers import adapter_base, model_config

    adp = tmp_path / "export-adapter"
    adp.mkdir()
    (adp / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct@deadbeef1234"}),
        encoding="utf-8",
    )
    assert adapter_base(str(adp)) == ("Qwen/Qwen2.5-1.5B-Instruct", "deadbeef1234")

    seen: list[tuple[str, str | None]] = []

    def fake_from_pretrained(source: str, *, revision: str | None = None, **_kw):
        seen.append((source, revision))
        return {"ok": True}

    monkeypatch.setattr(AutoConfig, "from_pretrained", fake_from_pretrained)
    cfg, resolved = model_config(str(adp))
    assert cfg == {"ok": True}
    assert resolved == "Qwen/Qwen2.5-1.5B-Instruct"
    assert seen == [("Qwen/Qwen2.5-1.5B-Instruct", "deadbeef1234")]


def test_export_on_adapter_and_bare_run_supports_copy_merge_gguf_and_ship_gate(
    tmp_path: Path,
) -> None:
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    _, run_dir, adp_dir = _make_tiny_base_and_adapter_run(tmp_path, blocked=False)

    # 1. --adapter copies export-adapter/ cleanly
    out_adp = tmp_path / "out-adapter"
    assert main(["export", str(adp_dir), "--adapter", "--out", str(out_adp)]) == EXIT_OK
    assert (out_adp / "adapter_config.json").is_file()

    # 2. --merged auto-merges bare <run> dir into standalone 16-bit HF checkpoint
    out_merged = tmp_path / "out-merged"
    assert main(["export", str(run_dir), "--merged", "--out", str(out_merged)]) == EXIT_OK
    assert (out_merged / "config.json").is_file()
    assert not (out_merged / "adapter_config.json").exists()

    # 3. --gguf auto-merges export-adapter/ before invoking converter
    stub = tmp_path / "stub_gguf.py"
    payload = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    stub.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert (pathlib.Path(args[0]) / 'config.json').is_file()\n"
        f"open(args[args.index('--outfile') + 1], 'wb').write({payload!r})\n",
        encoding="utf-8",
    )
    out_gguf = tmp_path / "out-gguf"
    assert (
        main(["export", str(adp_dir), "--gguf", "--quant", "f16", "--converter", str(stub), "--out", str(out_gguf)])
        == EXIT_OK
    )
    assert (out_gguf / "model.gguf").read_bytes()[:4] == b"GGUF"

    # 4. Gate-blocked <run>/adapter is REFUSED without --export-anyway, allowed with it
    _, blocked_run, blocked_adp = _make_tiny_base_and_adapter_run(tmp_path, blocked=True)
    out_refused = tmp_path / "out-blocked-refused"
    assert main(["export", str(blocked_adp), "--adapter", "--out", str(out_refused)]) == EXIT_REFUSED
    assert not out_refused.exists()

    out_anyway = tmp_path / "out-blocked-anyway"
    assert (
        main(["export", str(blocked_adp), "--adapter", "--export-anyway", "--out", str(out_anyway)])
        == EXIT_OK
    )
    assert (out_anyway / "adapter_config.json").is_file()
    assert (out_anyway / "blocked-export.json").is_file()
    assert not (blocked_run / "export-adapter").exists()


def test_push_supports_export_adapter_model_card_and_enforces_ship_gate_on_blocked_adapter(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    import huggingface_hub

    _, _, adp_dir = _make_tiny_base_and_adapter_run(
        tmp_path, blocked=False, hub_model_label="Qwen/Qwen2.5-1.5B-Instruct"
    )
    _, _, blocked_adp = _make_tiny_base_and_adapter_run(
        tmp_path, blocked=True, hub_model_label="Qwen/Qwen2.5-1.5B-Instruct"
    )

    uploads: list[dict] = []

    class FakeUrl(str):
        repo_id = "alice/my-lora"

    class FakeHfApi:
        def create_repo(self, repo_id, *, private=True, exist_ok=True):
            return FakeUrl(f"https://huggingface.co/{repo_id}")

        def repo_info(self, repo):
            return type("Info", (), {"private": True})()

        def upload_folder(self, *, repo_id, folder_path, **_kw):
            uploads.append({"kind": "folder", "repo_id": repo_id, "folder": str(folder_path)})

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, **_kw):
            uploads.append(
                {
                    "kind": "file",
                    "repo_id": repo_id,
                    "path_in_repo": path_in_repo,
                    "content": path_or_fileobj.decode("utf-8"),
                }
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)

    # 1. Passing export-adapter/ uploads adapter AND full model card (base_model, actuator, Verdict)
    assert main(["push", str(adp_dir), "--repo", "alice/my-lora"]) == EXIT_OK
    assert len(uploads) == 2
    assert Path(uploads[0]["folder"]).resolve() == adp_dir.resolve()
    card = uploads[1]["content"]
    assert "base_model: Qwen/Qwen2.5-1.5B-Instruct" in card
    assert "library_name: peft" in card
    assert "- actuator" in card
    assert "not do measurably worse" in card or "can be exported" in card

    # 2. Gate-blocked <run>/adapter MUST be refused without --export-anyway
    uploads.clear()
    assert main(["push", str(blocked_adp), "--repo", "alice/my-lora"]) == EXIT_REFUSED
    assert uploads == []

    # 3. With --export-anyway, gate-blocked <run>/adapter uploads with blocked notice on card
    assert main(["push", str(blocked_adp), "--repo", "alice/my-lora", "--export-anyway"]) == EXIT_OK
    assert len(uploads) == 2
    assert "blocked export" in uploads[1]["content"]


def test_eval_cli_resolves_bare_run_and_defaults_data_to_heldout(tmp_path: Path, monkeypatch) -> None:
    from actuator.eval import judge

    run_dir = tmp_path / "run"
    adp = run_dir / "export-adapter"
    adp.mkdir(parents=True)
    (adp / "adapter_config.json").write_text('{"base_model_name_or_path": "org/base"}', encoding="utf-8")
    data = tmp_path / "sample.jsonl"
    data.write_text('{"prompt": "Q", "completion": "A"}\n', encoding="utf-8")

    seen: list[dict] = []

    def fake_measure(model, *, evals, data=None, **_kw):
        seen.append({"model": str(model), "evals": list(evals), "data": data})
        return {
            "scores": {},
            "heldout": {"metric": "nll", "n": 1, "mean": 1.0, "unscored": 0},
            "numerics": ["cpu", "float32"],
        }

    monkeypatch.setattr(judge, "measure_model", fake_measure)
    assert main(["eval", str(run_dir), "--data", str(data)]) == EXIT_OK
    assert seen == [{"model": str(adp), "evals": ["heldout"], "data": str(data)}]


def test_windows_venv_executable_paths(monkeypatch) -> None:
    import os
    import sys
    from pathlib import PurePosixPath, PureWindowsPath

    from actuator.adapters import llmcompressor
    from actuator.doors import heretic

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(sys, "prefix", r"C:\venv")
    monkeypatch.setattr(heretic, "Path", PureWindowsPath)
    monkeypatch.setattr(llmcompressor, "Path", PureWindowsPath)
    assert heretic.program().parts[-2:] == ("Scripts", "heretic.exe")
    assert llmcompressor.python().parts[-2:] == ("Scripts", "python.exe")

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(sys, "prefix", "/opt/venv")
    monkeypatch.setattr(heretic, "Path", PurePosixPath)
    monkeypatch.setattr(llmcompressor, "Path", PurePosixPath)
    assert heretic.program().parts[-2:] == ("bin", "heretic")
    assert llmcompressor.python().parts[-2:] == ("bin", "python")


def test_gguf_tools_offline_refuses_without_network_and_cache_fallback_works(
    tmp_path: Path, monkeypatch
) -> None:
    import sys

    from actuator.actuators import _gguf_tools, quantize

    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-venv"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def boom(*_a, **_kw):
        raise AssertionError("network must not be touched when offline")

    monkeypatch.setattr(_gguf_tools, "_download", boom)
    assert _gguf_tools.ensure_tools(need_quantize=True) is None

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    assert main(["export", "--gguf", str(model), "--out", str(tmp_path / "out")]) == EXIT_REFUSED

    cached = tmp_path / "cache" / "actuator" / "llama.cpp" / "convert" / "convert_hf_to_gguf.py"
    cached.parent.mkdir(parents=True)
    cached.write_text("# stub", encoding="utf-8")
    # A copy counts only once it matches the pinned list: this stub is the list here.
    blob = _gguf_tools._digest("convert", b"# stub")
    monkeypatch.setattr(_gguf_tools, "_CONVERTER", f"{blob} 6 convert_hf_to_gguf.py")
    assert quantize._tools() == tmp_path / "cache" / "actuator" / "llama.cpp"


def test_gguf_locate_tools_prefers_complete_cache_over_partial_prefix_and_quantized_eval_finds_cache(
    tmp_path: Path, monkeypatch
) -> None:
    import os
    import sys

    from actuator.actuators import _gguf_tools
    from actuator.eval import quantized as eval_quantized

    exe = ".exe" if os.name == "nt" else ""
    prefix = tmp_path / "ro-venv"
    cache_home = tmp_path / "cache"
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    # Partial install in sys.prefix: only llama-quantize, missing converter and llama-perplexity.
    partial_quant = prefix / "llama.cpp" / "bin" / f"llama-quantize{exe}"
    partial_quant.parent.mkdir(parents=True)
    partial_quant.write_text("#!/bin/sh\n", encoding="utf-8")

    # Complete install in cache: converter + llama-quantize + llama-perplexity.
    cache_root = cache_home / "actuator" / "llama.cpp"
    (cache_root / "convert").mkdir(parents=True)
    (cache_root / "bin").mkdir(parents=True)
    (cache_root / "convert" / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    (cache_root / "bin" / f"llama-quantize{exe}").write_text("#!/bin/sh\n", encoding="utf-8")
    cache_ppl = cache_root / "bin" / f"llama-perplexity{exe}"
    cache_ppl.write_text("#!/bin/sh\n", encoding="utf-8")

    # A copy counts only once it matches the pinned list: the cache's stubs are the list here,
    # so the prefix's lone llama-quantize is an incomplete copy of the programs.
    stub = b"#!/bin/sh\n"
    blob = _gguf_tools._digest("convert", b"# stub\n")
    monkeypatch.setattr(_gguf_tools, "_CONVERTER", f"{blob} 7 convert_hf_to_gguf.py")
    monkeypatch.setattr(_gguf_tools, "_asset", lambda: ("stub.tar.gz", "0" * 64))
    digest = _gguf_tools._digest("bin", stub)
    monkeypatch.setattr(
        _gguf_tools,
        "_BINARIES",
        {"stub.tar.gz": f"{digest} 10 llama-perplexity{exe}\n{digest} 10 llama-quantize{exe}"},
    )

    # Zero-arg locate_tools() and capability-filtered locate_tools() both pick the complete cache dir.
    assert _gguf_tools.locate_tools() == cache_root
    assert _gguf_tools.locate_tools(need_converter=True, need_quantize=True) == cache_root
    assert _gguf_tools.locate_tools(need_perplexity=True) == cache_root

    # eval/quantized._tool finds llama-perplexity in cache dir when sys.prefix lacks it.
    assert eval_quantized._tool("llama-perplexity") == cache_ppl


def test_attention_model_problem_surfaces_gated_repo_refusal_directly(monkeypatch) -> None:
    transformers = pytest.importorskip("transformers")
    from huggingface_hub.errors import GatedRepoError

    from actuator.adapters.trl.fastpath import attention_model_problem
    from actuator.errors import ActuatorRefusal

    def fake_from_pretrained(*_a, **_kw):
        from huggingface_hub.utils import httpx

        resp = httpx.Response(
            401,
            request=httpx.Request(
                "GET", "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/resolve/main/config.json"
            ),
        )
        cause = GatedRepoError("401 Client Error: Cannot access gated repo", response=resp)
        raise OSError(
            "You are trying to access a gated repo. Make sure to have access to it at "
            "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct. 401 Client Error."
        ) from cause

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_from_pretrained)
    with pytest.raises(ActuatorRefusal) as exc_info:
        attention_model_problem("meta-llama/Llama-3.2-3B-Instruct")
    msg = str(exc_info.value).lower()
    assert "padding-free" not in msg
    assert "gated" in msg or "access" in msg or "token" in msg
    assert exc_info.value.code == "gated_model"
    assert exc_info.value.remedies


def test_gguf_tools_wraps_interrupted_download_and_corrupt_archive_into_refusal(
    tmp_path: Path, monkeypatch
) -> None:
    import http.client
    import tarfile
    import urllib.request

    from actuator.actuators import _gguf_tools, quantize
    from actuator.errors import ActuatorRefusal

    # 1. Interrupted HTTP download raises OSError (not raw IncompleteRead) and maps to refusal.
    def incomplete_urlopen(*_a, **_kw):
        raise http.client.IncompleteRead(b"partial", expected=100)

    monkeypatch.setattr(urllib.request, "urlopen", incomplete_urlopen)
    with pytest.raises(OSError, match="interrupted"):
        _gguf_tools._download("https://example.invalid/llama.tar.gz", tmp_path / "dl.tar.gz")

    # 2. Corrupt archive raises OSError (not raw TarError/EOFError).
    corrupt = tmp_path / "corrupt.tar.gz"
    corrupt.write_bytes(b"not a valid gzip tar archive")
    with pytest.raises(OSError, match="could not extract"):
        _gguf_tools._extract_stripped(corrupt, tmp_path / "out-corrupt")

    # Truncated gzip stream inside a tar.gz triggers EOFError -> OSError.
    import hashlib

    good_tar = tmp_path / "good.tar.gz"
    sample = tmp_path / "payload.bin"
    sample.write_bytes(b"".join(hashlib.sha256(str(i).encode()).digest() for i in range(512)))
    with tarfile.open(good_tar, "w:gz") as bundle:
        bundle.add(sample, arcname="pkg/payload.bin")
    raw_tar = good_tar.read_bytes()
    truncated = tmp_path / "truncated.tar.gz"
    truncated.write_bytes(raw_tar[: len(raw_tar) // 2])
    with pytest.raises(OSError, match="could not extract"):
        _gguf_tools._extract_stripped(truncated, tmp_path / "out-trunc")

    # 3. quantize.gguf_tools surfaces ensure_tools OSError as export_tools_missing refusal.
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-venv"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("ACTUATOR_OFFLINE", raising=False)
    monkeypatch.setattr(_gguf_tools, "_asset", lambda: ("llama-test.tar.gz", "0" * 64))
    with pytest.raises(ActuatorRefusal) as exc_info:
        quantize.gguf_tools(["q4_k_m"], verbose=False)
    assert exc_info.value.code == "export_tools_missing"


def test_merge_load_reads_training_precision_dtype_from_receipt(tmp_path: Path) -> None:
    from actuator.actuators import quantize
    from actuator.audit.receipt import write_receipt

    run_dir = tmp_path / "run"
    adp_dir = run_dir / "export-adapter"
    adp_dir.mkdir(parents=True)
    (adp_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base-model"}), encoding="utf-8"
    )
    write_receipt(
        run_dir,
        {
            "schema": "actuator.receipt/v1",
            "run": {"id": "run", "model": "org/base-model", "transform": "sft", "seed": 0},
            "provenance": {"original_sources": {}},
            "training": {"precision": {"dtype": "bfloat16", "autocast": True}},
        },
    )
    loaded = quantize._merge_load(run_dir, adp_dir)
    assert loaded["dtype"] == "bfloat16"
