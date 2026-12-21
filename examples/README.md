# Examples

Runnable Python scripts, `mergekit` configurations, and built-in sample data for Actuator's Python SDK, training control hooks, custom RL environments, and model merging.

For end-to-end guides, see [Quickstart](../docs/quickstart.md), [Recipes & YAML](../docs/recipes.md), [Reinforcement Learning](../docs/rl.md), [Agent Harnesses](../docs/harness.md), [Export & Transform](../docs/export.md), and [Python SDK](../docs/python-sdk.md).

---

## Python Scripts

| Script | What it shows | Quick run |
| --- | --- | --- |
| [`attach_control_trl.py`](attach_control_trl.py) | Attaching `ControlConfig` (`SafetyGuard`, `PreservationAnchor`, `AdaptiveKLController`) to any Hugging Face / TRL trainer with `attach_control()`. Runs a zero-GPU local walkthrough when invoked directly. (Early stopping uses the trainer's own callback: `actuator train --early-stop`.) | `python examples/attach_control_trl.py` |
| [`custom_rl_env.py`](custom_rl_env.py) | Subclassing `RolloutEnvironment`, registering a custom `env:` environment, and exporting a standalone GRPO reward callable (`examples/custom_rl_env.py:json_answer_reward`). | `python examples/custom_rl_env.py` |

---

## Merge Configurations (`examples/merge/`)

These files are `mergekit` configurations read directly by `actuator merge`, which merges the listed models and scores the result against each parent model. Export any LoRA run as full merged weights first (`actuator export RUN --merged --out RUN/merged`), then run `actuator merge FILE --out DIR [--data my-eval.jsonl]`.

| File | Method | Highlights |
| --- | --- | --- |
| [`merge-slerp-qwen3-8b.yaml`](merge/merge-slerp-qwen3-8b.yaml) | SLERP (`mergekit`) | Layer-wise attention/MLP interpolation + parent Verdict |
| [`merge-ties-llama3.1-8b.yaml`](merge/merge-ties-llama3.1-8b.yaml) | TIES (`mergekit`) | Sign-consensus multi-model merge + parent Verdict |

---

## Built-In Sample Data (`example:tiny-sft`)

Use the built-in `example:tiny-sft` dataset (128 short question-and-answer rows bundled in the wheel) for quick SFT and distillation smoke runs:

```bash
actuator train example:tiny-sft --model Qwen/Qwen3-4B --out runs/tiny-sft
```

---

## Recipes & Notebooks

- **YAML recipe catalog:** Ready-to-run SFT, Vision, preference, RL, distillation, compression, and agent-harness recipes runnable with `actuator run`. Browse with `actuator recipes list` or see [recipes/catalog/](../recipes/catalog/README.md).
- **Colab & Kaggle notebooks:** Free GPU notebooks in [notebooks/](../notebooks/README.md).
