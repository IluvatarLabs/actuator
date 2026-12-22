# Third-party notices

The data files and libraries below are other people's work. They are distributed under the
licences named here, not under the Apache License 2.0 in `LICENSE` or the GNU Affero General
Public License 3.0 in `COPYING`.

## GSM8K

- Files: `actuator/probes/packs/gsm8k-mini/prompts.jsonl`.
- Source: GSM8K (Grade School Math 8K; Cobbe et al., "Training Verifiers to Solve Math Word
  Problems", 2021), <https://huggingface.co/datasets/openai/gsm8k> at revision
  `740312add88f781978c0658806c59bc2815b9866`, file `main/test-00000-of-00001.parquet`.
- Licence: MIT License, reproduced below (the dataset card at that revision and
  <https://github.com/openai/grade-school-math>).
- Changes: 64 of the 1,319 test problems, chosen with `random.Random(0)`; each answer is the value
  after the problem's `####` marker with thousands separators removed, and the worked solutions are
  left out. The row indices are in `actuator/probes/packs/gsm8k-mini/pack.json`.

```text
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Libraries built into Actuator Studio's page

- Files: `actuator/ui/static/assets/` (the built page; the build puts these libraries' code in it).
- React, React DOM and Scheduler, <https://github.com/facebook/react>: MIT License,
  Copyright (c) Meta Platforms, Inc. and affiliates.
- markdown-to-jsx, <https://github.com/quantizor/markdown-to-jsx>: MIT License,
  Copyright (c) 2015-present Evan Jacobs.

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Optional dependencies and Studio add-ons

The optional Python extras declared in `pyproject.toml` and Actuator Studio's on-demand add-on
installer (`actuator/server/addons.py`) install the following direct third-party packages into the
user's environment rather than vendoring or bundling their source into `actuator-train` or
`actuator-studio`. Each package remains governed by its own upstream licence and copyright notices
shipped in its distribution:

### Agentic RL, harness adapters, and prompt/skill optimizers

- **`harbor`** (<https://pypi.org/project/harbor/>) — Apache License 2.0 (`Apache-2.0`; full text
  in `LICENSE`). Containerized task runner and verifier framework for `[harbor]` / `[harness]`.
- **`openenv`** (<https://pypi.org/project/openenv/>) — BSD 3-Clause License (`BSD-3-Clause`; see
  <https://opensource.org/license/bsd-3-clause> and the package's `LICENSE` metadata). Environment
  and harness capture runtime for `[harbor]` / `[harness]`.
- **`atif-scan`** (<https://pypi.org/project/atif-scan/>) — MIT License (`MIT`; see standard terms
  above and the package's distribution metadata). Trajectory static scanner for `[safeagents]` /
  `[harness]`.
- **`gepa`** (<https://pypi.org/project/gepa/>) — MIT License (`MIT`; see standard terms above and
  the package's distribution metadata). Reflective prompt optimizer for `[optimize]` / `[harness]`.
- **`skillopt`** (<https://pypi.org/project/skillopt/>) — MIT License (`MIT`; see standard terms
  above and the package's distribution metadata). Skill and instruction optimizer for `[optimize]` /
  `[harness]`.
- **`verifiers`** (<https://pypi.org/project/verifiers/>) — MIT License (`MIT`; see standard terms
  above and the package's distribution metadata). Verifiable multi-turn RL environment runtime for
  `[rl]`.

### Training, compression, evaluation, export, and Studio add-on libraries

- **`heretic-llm`** (<https://github.com/p-e-w/heretic>) — GNU Affero General Public License v3.0
  or later (`AGPL-3.0-or-later`). Isolated-environment refusal-removal tool invoked as an external
  subprocess by `actuator abliterate --backend heretic` and Studio's Refusal Removal add-on.
- **`mergekit`** (<https://pypi.org/project/mergekit/>) — GNU Lesser General Public License v3.0
  only (`LGPL-3.0-only`). Model-merging engine for `[merge]`.
- **`llmcompressor`** (<https://pypi.org/project/llmcompressor/>) — Apache License 2.0
  (`Apache-2.0`). Quantized vLLM export and compression runtime for `[vllm-export]`.
- **`vllm`** (<https://pypi.org/project/vllm/>) — Apache License 2.0 (`Apache-2.0`). Rollout and
  serving engine for `[vllm]` and `[rl]`.
- **`sentence-transformers`** (<https://pypi.org/project/sentence-transformers/>) — Apache License
  2.0 (`Apache-2.0`). Bi-encoder embedding and cross-encoder reranker trainer for `[embed]`.
- **`mlx-lm`** (<https://pypi.org/project/mlx-lm/>) — MIT License (`MIT`), and **`mlx-lm-lora`**
  (<https://pypi.org/project/mlx-lm-lora/>) — Apache License 2.0 (`Apache-2.0`). Apple Silicon
  training, evaluation, and compression runtimes for `[mlx]`.
- **`liger-kernel`** (<https://pypi.org/project/liger-kernel/>) — BSD 2-Clause License
  (`BSD-2-Clause`), **`bitsandbytes`** (<https://pypi.org/project/bitsandbytes/>) — MIT License
  (`MIT`), **`flash-linear-attention`** (<https://pypi.org/project/flash-linear-attention/>) — MIT
  License (`MIT`), and **`torchao`** (<https://pypi.org/project/torchao/>) — BSD 3-Clause License
  (`BSD-3-Clause`). Optional CUDA kernel, quantization, and linear-attention packages for `[cuda]`.
- **`lm-eval`** (<https://pypi.org/project/lm-eval/>) — MIT License (`MIT`). Benchmark evaluation
  harness for `[eval]`.
- **`optuna`** (<https://pypi.org/project/optuna/>) — MIT License (`MIT`). Hyperparameter search
  engine for `[search]`.
- **`markitdown`** (<https://pypi.org/project/markitdown/>) — MIT License (`MIT`). Document
  extraction (PDF/DOCX) for `[documents]`.
- **`trackio`** (<https://pypi.org/project/trackio/>) — MIT License (`MIT`), and **`tensorboard`**
  (<https://pypi.org/project/tensorboard/>) — Apache License 2.0 (`Apache-2.0`). Experiment
  tracking backends for `[track]`.
- **`math-verify`** (<https://pypi.org/project/math-verify/>) — Apache License 2.0 (`Apache-2.0`),
  and **`datasketch`** (<https://pypi.org/project/datasketch/>) — MIT License (`MIT`). Math
  verification and MinHash LSH deduplication in `[trl]`.
- **`sympy`** (<https://pypi.org/project/sympy/>), **`pint`** (<https://pypi.org/project/pint/>),
  **`rdkit`** (<https://pypi.org/project/rdkit/>), and **`scipy`**
  (<https://pypi.org/project/scipy/>) — BSD 3-Clause License (`BSD-3-Clause`). Scientific verifier
  packages for `[science]`.
