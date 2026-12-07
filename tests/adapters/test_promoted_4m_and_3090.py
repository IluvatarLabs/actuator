"""Unit tests for promoted 4M QSA indexer adaptation, consumer 3090 server, and catalog recipe."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

from actuator.adapters.trl import qsa_indexer_4m, serve_consumer
from actuator.recipes.catalog import fetch_catalog, list_catalog
from actuator.recipes.schema import ApplianceRecipe, load_recipe


class _StubBackbone(nn.Module):
    """Minimal CPU causal backbone exposing `.embed_tokens` and scripted logits steps."""

    def __init__(self, vocab_size: int, scripted_tokens: list[int]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, vocab_size)
        self.scripted_tokens = list(scripted_tokens)
        self.step = 0

    def reset(self) -> None:
        self.step = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any = None,
        use_cache: bool = True,
    ) -> SimpleNamespace:
        del cache, use_cache
        bsz, seq_len = input_ids.shape
        hidden = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32)
        if self.step < len(self.scripted_tokens):
            tok = self.scripted_tokens[self.step]
        else:
            tok = self.scripted_tokens[-1]
        self.step += 1
        hidden[:, -1, tok] = 10.0
        return SimpleNamespace(last_hidden_state=hidden)


class _StubQwen4Model(nn.Module):
    def __init__(self, vocab_size: int, scripted_tokens: list[int], eos_token_id: int = 2) -> None:
        super().__init__()
        from transformers import PretrainedConfig

        self.config = PretrainedConfig(eos_token_id=eos_token_id, num_hidden_layers=1)
        self.model = _StubBackbone(vocab_size, scripted_tokens)
        self.lm_head = nn.Identity()


class _StubTokenizer:
    def __init__(self, token_pieces: dict[int, str], eos_token_id: int = 2) -> None:
        self.token_pieces = dict(token_pieces)
        self.eos_token_id = eos_token_id
        self.template_calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        self.template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                **kwargs,
            }
        )
        eff = kwargs.get("reasoning_effort")
        thk = kwargs.get("enable_thinking")
        body = " | ".join(f"{m['role']}:{m['content']}" for m in messages)
        return f"[effort={eff},thinking={thk}] {body}"

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.eos_token_id if token == "<|im_end|>" else -1

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (i % 4) for i in range(max(1, min(16, len(text.split()))))]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        pieces = []
        for idx in ids:
            if skip_special_tokens and idx == self.eos_token_id:
                continue
            pieces.append(self.token_pieces.get(idx, ""))
        return "".join(pieces)


# ---------------------------------------------------------------------------
# Deliverable 1: Consumer 24 GB (1x/2x RTX 3090) OpenAI Server
# ---------------------------------------------------------------------------


def test_serve_consumer_cli_defaults_and_overrides() -> None:
    defaults = serve_consumer.parse_args([])
    assert defaults.model == "Qwen/Qwen4-35B-A3B"
    assert defaults.placement == "2gpu"
    assert defaults.split_layer == 20
    assert defaults.quantize_linears_4bit is False
    assert defaults.q_chunk == 512
    assert defaults.prefill_chunk == 2048
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8000
    assert defaults.served_model_name is None

    custom = serve_consumer.parse_args(
        [
            "--model",
            "Qwen/Qwen4-35B-A3B",
            "--placement",
            "1gpu",
            "--split-layer",
            "16",
            "--quantize-linears-4bit",
            "--q-chunk",
            "256",
            "--prefill-chunk",
            "1024",
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--served-model-name",
            "qwen4-local",
        ]
    )
    assert custom.model == "Qwen/Qwen4-35B-A3B"
    assert custom.placement == "1gpu"
    assert custom.split_layer == 16
    assert custom.quantize_linears_4bit is True
    assert custom.q_chunk == 256
    assert custom.prefill_chunk == 1024
    assert custom.host == "0.0.0.0"
    assert custom.port == 9001
    assert custom.served_model_name == "qwen4-local"


def test_serve_consumer_resolve_model_dir_local_and_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "local-qwen4"
    local_dir.mkdir()
    assert serve_consumer.resolve_model_dir(str(local_dir)) == local_dir

    downloaded = tmp_path / "hub-snap"
    downloaded.mkdir()
    seen_ids: list[str] = []

    def _fake_snapshot_download(repo_id: str) -> str:
        seen_ids.append(repo_id)
        return str(downloaded)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    resolved = serve_consumer.resolve_model_dir("Qwen/Qwen4-35B-A3B")
    assert resolved == downloaded
    assert seen_ids == ["Qwen/Qwen4-35B-A3B"]


def test_serve_consumer_render_messages_and_http_endpoints() -> None:
    pieces = {
        3: "<think>checked context</think>",
        4: "Final answer: 42",
        2: "<|im_end|>",
    }
    tok = _StubTokenizer(pieces, eos_token_id=2)

    rendered = serve_consumer._render_qwen4_messages(
        tok,
        [{"role": "user", "content": "What is the answer?"}],
        reasoning_effort="high",
        enable_thinking=True,
    )
    assert "effort=high" in rendered
    assert "thinking=True" in rendered

    # Fallback when tokenizer.apply_chat_template rejects kwargs
    class _FallbackTokenizer:
        def apply_chat_template(self, *_args: Any, **_kwargs: Any) -> str:
            raise TypeError("unsupported template kwarg")

    fallback_rendered = serve_consumer._render_qwen4_messages(
        _FallbackTokenizer(),
        [{"role": "user", "content": "hi"}],
        reasoning_effort="low",
    )
    assert "<|im_start|>user\nhi<|im_end|>" in fallback_rendered
    assert fallback_rendered.endswith("<|im_start|>assistant\n")

    model = _StubQwen4Model(vocab_size=16, scripted_tokens=[3, 4, 2], eos_token_id=2)
    srv, port = serve_consumer._start_local_openai_server(
        model,
        tok,
        host="127.0.0.1",
        port=0,
        devices=[],
        prefill_chunk=4,
        model_name="Qwen/Qwen4-35B-A3B",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # GET /health
        with opener.open(f"{base}/health", timeout=5.0) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
        assert health == {"status": "ok", "model": "Qwen/Qwen4-35B-A3B"}

        # GET /v1/models
        with opener.open(f"{base}/v1/models", timeout=5.0) as resp:
            assert resp.status == 200
            models_payload = json.loads(resp.read().decode("utf-8"))
        assert models_payload["object"] == "list"
        assert models_payload["data"][0]["id"] == "Qwen/Qwen4-35B-A3B"

        # POST /v1/chat/completions with top-level reasoning_effort
        tok.template_calls.clear()
        model.model.reset()
        req_body = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Compute answer"}],
            "reasoning_effort": "high",
            "temperature": 0.0,
            "top_p": 0.95,
            "max_tokens": 16,
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5.0) as resp:
            assert resp.status == 200
            chat_resp = json.loads(resp.read().decode("utf-8"))
        assert chat_resp["model"] == "Qwen/Qwen4-35B-A3B"
        msg = chat_resp["choices"][0]["message"]
        assert msg["content"] == "Final answer: 42"
        assert msg["reasoning_content"] == "checked context"
        assert chat_resp["choices"][0]["finish_reason"] == "stop"
        assert chat_resp["usage"]["completion_tokens"] == 3
        assert tok.template_calls[-1]["reasoning_effort"] == "high"

        # POST /v1/chat/completions with chat_template_kwargs.reasoning_effort + enable_thinking
        model.model.reset()
        req_body_ctk = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Second turn"}],
            "chat_template_kwargs": {"reasoning_effort": "medium", "enable_thinking": True},
            "max_tokens": 16,
        }
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(req_body_ctk).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req2, timeout=5.0) as resp:
            assert resp.status == 200
            chat_resp2 = json.loads(resp.read().decode("utf-8"))
        assert chat_resp2["choices"][0]["message"]["content"] == "Final answer: 42"
        assert tok.template_calls[-1]["reasoning_effort"] == "medium"
        assert tok.template_calls[-1]["enable_thinking"] is True

        # POST with chat_template_kwargs.enable_thinking=False does NOT inject reasoning_effort
        model.model.reset()
        req_body_off = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "No think"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 16,
        }
        req3 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(req_body_off).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req3, timeout=5.0) as resp:
            assert resp.status == 200
        assert "reasoning_effort" not in tok.template_calls[-1]
        assert tok.template_calls[-1]["enable_thinking"] is False

        # Unknown endpoint -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"{base}/v1/unknown", timeout=5.0)
        assert exc_info.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Deliverable 2: Promoted 4M QSA Indexer Module & Catalog Recipe
# ---------------------------------------------------------------------------


def test_qwen4_4m_catalog_recipe_fetches_and_validates_against_schema() -> None:
    path_by_id = fetch_catalog("distill/qwen4-4m-qsa-indexer")
    path_by_stem = fetch_catalog("qwen4-4m-qsa-indexer")
    assert path_by_id == path_by_stem
    assert path_by_id.is_file()

    distill_entries = list_catalog("distill")
    ids = [e["id"] for e in distill_entries]
    assert "distill/qwen4-4m-qsa-indexer" in ids

    raw = yaml.safe_load(path_by_id.read_text(encoding="utf-8"))
    validated = ApplianceRecipe.model_validate(raw)
    assert validated.model == "Qwen/Qwen4-35B-A3B"
    assert validated.transform.kind == "distill"
    assert validated.budget is not None and validated.budget.steps == 400
    assert validated.trainer_settings.learning_rate == pytest.approx(1e-3)
    assert validated.trainer_settings.max_length == 32768
    assert validated.trainer_settings.ple_cpu_offload is True
    assert validated.engine_args.get("fast_qsa") is True

    loaded = load_recipe(path_by_id)
    assert loaded.run.id == "qwen4-4m-qsa-indexer"
    assert loaded.trainer_args["max_target_pos"] == 4_194_304
    assert loaded.trainer_args["yarn_factor"] == pytest.approx(4.0)
    assert loaded.trainer_args["bg_margin_weight"] == pytest.approx(0.1)


def test_qsa_indexer_4m_recipe_loading_and_cli_override_precedence(tmp_path: Path) -> None:
    # 1. Resolve via catalog ID
    args_catalog = qsa_indexer_4m.parse_args(["--recipe", "distill/qwen4-4m-qsa-indexer"])
    assert args_catalog.model == "Qwen/Qwen4-35B-A3B"
    assert args_catalog.steps == 400
    assert args_catalog.lr == pytest.approx(1e-3)
    assert args_catalog.seq_len == 32_768
    assert args_catalog.grad_accum == 4
    assert args_catalog.warmup_steps == 20
    assert args_catalog.yarn_factor == pytest.approx(4.0)
    assert args_catalog.max_target_pos == 4_194_304
    assert args_catalog.orig_max_pos == 1_048_576
    assert args_catalog.bg_margin_weight == pytest.approx(0.1)
    assert args_catalog.experts_in_4bit is True
    assert args_catalog.split_layer is None
    assert args_catalog.output_dir == Path("runs/qwen4-4m-qsa-indexer/")

    # 2. Resolve via direct YAML path AND override explicit CLI flags (including --placement 2gpu)
    recipe_path = fetch_catalog("distill/qwen4-4m-qsa-indexer")
    corpus_file = tmp_path / "prose.jsonl"
    corpus_file.write_text('{"text": "sample"}\n', encoding="utf-8")

    args_override = qsa_indexer_4m.parse_args(
        [
            "--recipe",
            str(recipe_path),
            "--placement",
            "2gpu",
            "--steps",
            "25",
            "--lr",
            "5e-4",
            "--seq-len",
            "16384",
            "--bg-margin-weight",
            "0.25",
            "--no-experts-in-4bit",
            "--data-path",
            str(corpus_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args_override.steps == 25
    assert args_override.lr == pytest.approx(5e-4)
    assert args_override.seq_len == 16384
    assert args_override.bg_margin_weight == pytest.approx(0.25)
    assert args_override.experts_in_4bit is False
    assert args_override.split_layer == 20
    assert args_override.data_path == [corpus_file]
    assert args_override.output_dir == tmp_path / "out"

    # 3. Custom --split-layer overrides --placement 2gpu default of 20; --placement 1gpu clears it
    args_split = qsa_indexer_4m.parse_args(
        ["--recipe", "distill/qwen4-4m-qsa-indexer", "--placement", "2gpu", "--split-layer", "18"]
    )
    assert args_split.split_layer == 18

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen4-35B-A3B",
                "budget": {"steps": 120},
                "trainer_args": {
                    "split_layer": 20,
                    "experts_in_4bit": False,
                    "data_paths": [str(corpus_file)],
                },
            }
        ),
        encoding="utf-8",
    )
    args_1gpu = qsa_indexer_4m.parse_args(
        ["--recipe", str(custom_yaml), "--placement", "1gpu", "--experts-in-4bit"]
    )
    assert args_1gpu.steps == 120
    assert args_1gpu.split_layer is None
    assert args_1gpu.experts_in_4bit is True
    assert args_1gpu.data_path == [corpus_file]
