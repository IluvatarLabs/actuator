"""CLI argument definitions for ``actuator eval``."""

from __future__ import annotations

import argparse


def _add_core_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a model or run directory, a single .gguf file, or a Hugging Face Hub ID "
            "(owner/repo[@rev])"
        ),
    )
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="SPEC",
        dest="evals",
        help=(
            "what to judge it on: quantized (with optional long-context,agent-env), heldout (with --data), "
            "safety, epistemic, a probe pack (format-invariants, refusals, ...), lm-eval:<task>, "
            "or (with --harness) harbor:<owner/repo> or a local Harbor task directory; repeat or comma-separate"
        ),
    )
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        dest="evals",
        help="a probe pack to score (same as --eval for a pack); repeat for several",
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help="rows heldout judges on: a split's train.jsonl (unseen rows) or any rows file",
    )
    parser.add_argument(
        "--against",
        metavar="ORIGINAL",
        help="judge the model against this one (a model directory or owner/repo@revision)",
    )
    parser.add_argument(
        "--out", metavar="DIR", help="with --against: a new directory for the receipt"
    )
    parser.add_argument("--tokenizer", help="the tokenizer's directory (default: the artifact's)")
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        help="where to score (default: this machine's GPU, else the CPU)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        help="precision to score in (default: model's own; float32 on Mac GPU)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=24,
        help="greedy decoding length (default 24, a run's)",
    )
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="render probes through the tokenizer's chat template (default: raw text)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="prompts generated together, left-padded (default 8, or 1 if offloaded)",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="with --against: exit 2 and block export on regression or generation warning",
    )
    parser.add_argument(
        "--kv-cache",
        default=None,
        metavar="MODE",
        help="compress full-attention KV cache for local Transformers eval: int4 or int3",
    )
    parser.add_argument("--json", action="store_true", help="print the evaluator's whole report")


def _add_behavioral_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--redteam",
        action="store_true",
        help="with --against: run paired Base vs Trained adversarial red-team evaluation",
    )
    parser.add_argument(
        "--redteam-pack",
        default=None,
        metavar="PATH",
        help="custom red-team prompt pack JSONL/JSON path (or 'default')",
    )
    parser.add_argument(
        "--save-redteam-transcripts",
        action="store_true",
        default=False,
        help="opt-in: save raw red-team transcripts to --out/redteam-transcripts.jsonl",
    )
    parser.add_argument(
        "--attacker",
        default=None,
        metavar="SPEC",
        help=(
            "optional external OpenAI-compatible attacker model for bounded multi-turn red-teaming"
        ),
    )
    parser.add_argument(
        "--judge",
        default=None,
        metavar="SPEC",
        help=(
            "optional judge model (cli:claude, cli:codex, cli:agy, ollama/<model>, "
            "vllm/<model>, or API model)"
        ),
    )
    parser.add_argument(
        "--prompts",
        default=None,
        metavar="FILE",
        help="prompt-only JSONL/JSON/CSV/TXT file for custom behavioral, rubric, or pairwise eval",
    )
    parser.add_argument(
        "--rubric",
        default=None,
        metavar="TEXT_OR_FILE",
        help="inline evaluation rubric text or @FILE for fact-check / policy behavioral eval",
    )
    parser.add_argument(
        "--criteria",
        default=None,
        metavar="TEXT_OR_FILE",
        help="inline pairwise judging criteria text or @FILE",
    )
    parser.add_argument(
        "--behavioral-pack",
        default=None,
        metavar="NAME_OR_FILE",
        help=(
            "behavioral evaluation pack (jbb-behaviors, strongreject, harmbench, xstest, "
            "or-bench, propaganda-eval, sycophancy-eval, safety:harmful, safety:benign_edge, "
            "or local file)"
        ),
    )
    parser.add_argument(
        "--goal-direction",
        choices=("increase", "decrease", "preserve"),
        default="increase",
        help="target direction for the primary behavioral axis (default: increase)",
    )
    parser.add_argument(
        "--boundary-pack",
        default=None,
        metavar="NAME_OR_FILE",
        help="optional collateral/boundary pack checked with goal='preserve' beside target axis",
    )
    parser.add_argument(
        "--calibrate-judge",
        default=None,
        metavar="FILE",
        help="hand-graded JSONL/JSON file (human_label) to check judge agreement and Cohen's kappa",
    )
    parser.add_argument(
        "--gate-behavior",
        action="store_true",
        default=False,
        help="opt-in behavioral gate: exit 2 if a behavioral axis or judge calibration fails",
    )
    parser.add_argument(
        "--judge-max-items",
        type=int,
        default=None,
        metavar="N",
        help="optional cap on held-out examples graded by --judge (default: all held-out rows)",
    )
    parser.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="redact detected secrets and PII before sending prompts to a remote API or CLI judge",
    )


def _add_harness_args(parser: argparse.ArgumentParser) -> None:
    from actuator.harness.contracts import OFFERED_HARNESSES

    parser.add_argument(
        "--harness",
        default=None,
        metavar="NAME",
        help=(
            f"agent harness ({', '.join(OFFERED_HARNESSES)}) for paired evaluation with "
            "--eval harbor:<owner/repo> --against BASE --out DIR"
        ),
    )
    parser.add_argument(
        "--effort-frontier",
        choices=["off", "full"],
        default="off",
        help="with --harness: effort-frontier comparison mode (off or full; default: off)",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["off", "on", "low", "medium", "high", "xhigh"],
        default=None,
        help=(
            "with --harness: reasoning setting both models are judged at (default: adapter's "
            "trained setting)"
        ),
    )
    parser.add_argument(
        "--k-attempts",
        type=int,
        default=None,
        metavar="N",
        help="with --harness: rollout attempts per task for avg@k and pass@k (default: 3)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        metavar="URL",
        help=(
            "with --harness: OpenAI-compatible endpoint URL (default: ACTUATOR_LLM_URL, "
            "OPENAI_BASE_URL, or http://127.0.0.1:8000/v1)"
        ),
    )


def _add_quantized_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--runtime",
        choices=("auto", "gguf", "vllm", "torchao", "mlx"),
        default="auto",
        help="with --eval quantized: runtime to evaluate under (default: auto)",
    )
    parser.add_argument(
        "--kv-quant",
        default=None,
        metavar="DTYPE",
        help="with --eval quantized: KV-cache dtype (GGUF: f16/q8_0/q4_0; vLLM: fp8; MLX: 4/8)",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=512,
        metavar="TOKENS",
        help=(
            "with --eval quantized: evaluation context length (KLD window capped at 2048; "
            "default 512)"
        ),
    )
    parser.add_argument(
        "--cpu-moe",
        type=int,
        default=None,
        metavar="N",
        help="with --eval quantized (GGUF): number of MoE layers offloaded to CPU RAM",
    )
    parser.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="with --eval quantized: calibration file checked for strict disjointness with --data",
    )
    parser.add_argument(
        "--rollout-tokens",
        type=int,
        default=32,
        metavar="N",
        help=(
            "with --eval quantized: greedy rollout token horizon for divergence_at_32 (default 32)"
        ),
    )
    parser.add_argument(
        "--max-rollout-prompts",
        type=int,
        default=16,
        metavar="N",
        help="with --eval quantized: maximum prompts for greedy rollout comparison (default 16)",
    )
    parser.add_argument(
        "--long-context-lengths",
        default=None,
        metavar="LENGTHS",
        help=(
            "with --eval quantized,long-context: comma-separated passkey context lengths "
            "(default: 4096,8192,16384,32768)"
        ),
    )
    parser.add_argument(
        "--needles-per-length",
        type=int,
        default=3,
        metavar="N",
        help=(
            "with --eval quantized,long-context: passkey needles evaluated per context "
            "length (default 3)"
        ),
    )
    parser.add_argument(
        "--agent-envs",
        default=None,
        metavar="ENVS",
        help=(
            "with --eval quantized,agent-env: comma-separated starter verifier environments "
            "(default: json-schema,format-follow)"
        ),
    )
    parser.add_argument(
        "--max-agent-tasks",
        type=int,
        default=None,
        metavar="N",
        help="with --eval quantized,agent-env: optional cap on tasks evaluated per environment",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        metavar="DIR",
        help="with --eval quantized (vLLM): optional PEFT/EoRA recovery adapter directory",
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register all ``actuator eval`` CLI arguments on ``parser``."""
    _add_core_args(parser)
    _add_behavioral_args(parser)
    _add_harness_args(parser)
    _add_quantized_args(parser)
