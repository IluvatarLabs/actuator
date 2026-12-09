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
