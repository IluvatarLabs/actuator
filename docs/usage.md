# Using Actuator

Every journey on this page is one command. Each section says what the command
writes and how to read the result; the [README](../README.md) is the short
version. Control is optional and has its own section ([Control](#control-optional)).
To keep your own trainer and evaluator in charge, see
[native workflows](native-workflows.md); to attach Actuator's control to your own
trainer, see [integration](integration.md).

> **Where it runs.** Tested on Linux with NVIDIA GPUs. Experimental on an Apple Silicon
> Mac: the `mlx` engine's training and the MLX export have not yet been run on a Mac. See also the [known limits](#known-limits).

## Install

```bash
sh scripts/install.sh --source .
```

The installer detects the machine and installs into one directory, `./actuator-env`
unless `--dir` names another: a pinned uv, a uv-managed Python 3.12, and Actuator with
the matching torch build and these extras, at the versions `uv.lock` records, with `eval` and `search` on every machine:

| Machine | Extras |
| --- | --- |
| NVIDIA GPU (Linux) | `trl`, `cuda`; `vllm` where torch's CUDA 13.0 build fits (a CUDA 13 driver); `unsloth` on x86_64 with `--with-unsloth` |
| Apple Silicon (macOS 14 or newer) | `trl`, `mlx` |
| Anything else | `trl` (on the CPU) |

On Linux `gcc` is needed too (`sudo apt install gcc`). On an NVIDIA machine Triton, which the
`cuda` extra brings, builds a small launcher with it when a model runs.

The installer also places llama.cpp's pinned converter, which runs in Actuator's own
environment, beside the prebuilt `llama-quantize` under that directory, for `actuator export`. It
prints each choice and its reason, then the two ways to start: the app, `actuator ui`,
and the command line, `actuator train`; `--dry-run` installs nothing.
Delete the directory to uninstall; uv's download cache (`~/.cache/uv`) lives outside
it. `--source .` installs a clone of https://github.com/IluvatarLabs/actuator, which
carries its `uv.lock`; a wheel or a URL given with `--source` needs `--constraints FILE`,
a file exported from that `uv.lock`. On ARM (aarch64) Linux the installer leaves
out torchao, which PyTorch's CUDA indexes publish for x86_64 only, so
`export --torchao` and quantization-aware training need an x86_64 machine. Wherever this
page says `actuator` or `pip`, an installer user runs `actuator-env/bin/actuator` or
`actuator-env/bin/pip`.

By hand, from the repository root (Python 3.11 or newer; verified with 3.12):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[trl]"
```

With the `cuda` extra, a C compiler is needed here too.

The base install (`pip install -e .`: pydantic and pyyaml) validates recipes, explains
receipts and coordinates native workflows; `trl` adds the trainer. The other extras:
`cuda` (Liger, the Hub's FlashAttention kernel, bitsandbytes, and torchao on x86_64;
Linux), `unsloth` (Unsloth's engine;
x86_64 Linux), `vllm` (Linux), `mlx` (Apple Silicon), `eval` (lm-eval with its `hf`
and `ifeval` extras, for `lm-eval:<task>`; lm-eval's `tasks` extra, which builds C++,
is added by hand when a task needs it: `pip install 'lm-eval[tasks]'`), `search`
(`actuator search`), `track` (trackio and TensorBoard, [to track a run](#track-a-run)),
`merge` (mergekit, [to merge models](#merge-models)), `documents` (markitdown),
`grammar` (grammar-constrained evaluation), `docs` (the documentation site's builder)
and `dev`. The installer adds none of `track`, `merge` and `documents`: each is opt-in,
added by hand when a journey needs it.

Two tools have environments of their own, which the installer makes beside llama.cpp's
only when asked: `--with-llmcompressor` (llm-compressor, for
[`export --vllm`](#quantize)) and `--with-heretic` (heretic, for
[`actuator abliterate`](#remove-refusals)), as in
`sh scripts/install.sh --source . --with-heretic`, run from the folder you cloned; where
`actuator-env` already exists, give it a new folder with `--dir` or delete `actuator-env`
first ([update an install](#update-an-install)). `--with-unsloth` adds Unsloth's engine
to Actuator's own environment, on x86_64 Linux with an NVIDIA GPU (elsewhere the installer
stops before downloading anything); a run trains on it only when you choose it,
`actuator train DATA --engine unsloth` ([the engines](#train-in-one-command)).
`--with-harbor` adds Harbor, which plays [tasks in containers](#tasks-in-containers), on
Linux with Docker, which the installer neither installs nor starts.

On the `trl` engine, offline (`HF_HUB_OFFLINE=1`), the `kernels` package does not find the
cached FlashAttention build for padding-free batching by itself, so `training.padding_free`
is refused with "Cannot find a local snapshot" (Actuator's own engine never loads that
build). The one online run that fetches it needs
`DO_NOT_TRACK=0` set for that run: under Actuator's default, `DO_NOT_TRACK=1`, kernels 0.16
cannot check the build's publisher, so it downloads nothing. After that run, point it at
the cached build with
`LOCAL_KERNELS=kernels-community/flash-attn2=<cache>/kernels--kernels-community--flash-attn2/snapshots/7179d444e21b2879ebb36d9b6b711dfc1f2d2a25`,
where `<cache>` is `KERNELS_CACHE`, else `HF_HUB_CACHE` (by default `$HF_HOME/hub`).

### Update an install

```bash
git pull
rm -rf actuator-env
sh scripts/install.sh --source .
```

In the folder you cloned, `git pull` brings the new source and its `uv.lock`, and the
installer installs it into a fresh folder: it refuses one that is not empty, so delete
`actuator-env` first, as above, or keep it and give the install a new folder with `--dir`
and `source` that folder's `bin/activate`. The new environment holds only what this install
puts in it: give it the same `--with-...` options as before, and repeat any `pip install`
you made into the old one. It reuses what uv's download cache already holds.

### Windows, through WSL2

```powershell
wsl.exe --install
wsl.exe --update
wsl.exe
```

On Windows with an NVIDIA GPU, Actuator runs inside WSL2, Windows' own Linux, set up as
NVIDIA's [CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
describes. First install NVIDIA's Windows driver for your card
([nvidia.com/Download](https://www.nvidia.com/Download/index.aspx)). It is the only
driver you need: do not install a Linux NVIDIA driver inside WSL2, which NVIDIA's guide
says not to do, since the Windows driver already reaches it. Then, in a Windows
terminal, install WSL2 and bring its kernel up to date (the first two commands), and
open its Ubuntu shell (`wsl.exe`). In that shell, follow the Linux install
[above](#install). This route is not yet tested.

### Docker

```bash
docker build -t actuator .
docker run --gpus all --ipc=host --rm -it \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/Actuator:/root/Actuator" \
  -v "$PWD:/workspace" \
  actuator train my-data.jsonl
```

The repository's `Dockerfile` builds an image (the first command, from the repository's
root) in which the installer above has installed Actuator on its CUDA 13.0 route: torch's
CUDA 13.0 build, the CUDA levers and vLLM, on a CUDA 13.0 base image. The computer that
runs it needs an NVIDIA driver for CUDA 13 (R580 or newer) and NVIDIA's Container Toolkit,
which Docker's `--gpus` uses. The image's command is `actuator`, so what follows the image's
name is the subcommand, here `train my-data.jsonl`; with none, it prints `actuator --help`.
`--ipc=host` gives PyTorch's data-loading workers the shared memory they pass batches
through. The three mounts keep things on this computer: the Hugging Face cache, so a model
downloads once; `~/Actuator`, so the original model's scores are kept between runs; and the
folder you run it from, the container's working folder, so your data is read from it and
each run's folder (under `runs/`) stays there. A gated model also needs your Hugging Face
token: add `-e HF_TOKEN`, with the token in `HF_TOKEN`. `actuator ui` inside the container
serves on the container's own 127.0.0.1, which a browser outside it cannot reach: on Linux,
add `--network host` and end the command with `actuator ui` in place of `actuator train
my-data.jsonl`, then paste the address it prints into your browser. This route is not yet
tested.

## Train in one command

```bash
actuator train my-data.jsonl
```

`train` does this, in order; a step that cannot be done refuses with the reason and
the next action, before any training:

1. **Reads your rows**: a local `.jsonl`, `.json`, `.csv`, `.parquet` or `.txt` file, a
   dataset Actuator ships (`example:tiny-sft`), or a Hugging Face dataset, named as the
   Hub's dataset viewer names it, `owner/name[/config[/split]][@revision]`
   (`openai/gsm8k/main/train`; no split means `train`), read with `datasets` at that
   revision; or several of these, [mixed](#several-datasets). First the Hub is asked
   whether the dataset can be read: a gated, private or missing dataset is refused at
   once, naming it, with its own next step; when the Hub cannot be asked (offline, no
   network), a copy already downloaded still loads. Then,
   before anything downloads, the split is checked against the Hub's list of the
   dataset's splits, and one it lacks is refused, naming the splits it has
   (`HuggingFaceH4/ultrachat_200k` and `HuggingFaceH4/ultrafeedback_binarized` have no
   `train`). Each row is mapped to one of TRL's formats, told by that format's own
   fields, in one fixed order. When you chose the method (`--goal`), the first format
   it trains wins; otherwise the first of:
   1. preference pairs: `chosen` and `rejected`, with `prompt` when there is one (a
      text `prompt` beside answers given as chat turns is not trained on: the prompt is
      the turns both answers share, TRL's own rule);
   2. labelled answers: `prompt`, `completion` and `label` (true or false);
   3. conversations: `messages`, each turn a `role` and its content (a turn with no
      `role` is refused; where the turns are ShareGPT's `from`/`value`, the refusal says
      to read them with `--columns COLUMN=conversations`); then ShareGPT's
      `conversations`, with `system` and `tools`, tool calls and tool replies included,
      in TRL's tool-calling form (a `conversations` column already in `role`/`content`
      turns is read as it is);
   4. Dolly: `instruction`, `context`, `response`, the context after the instruction;
   5. Alpaca: `instruction` and `output`, with `input`, `system` and `history`;
   6. `prompt` and `completion`;
   7. `prompt` alone;
   8. `text`.

   So `HuggingFaceH4/ultrafeedback_binarized/default/train_prefs` trains DPO on its
   pairs (`--goal sft` reads its `messages` instead),
   `HuggingFaceH4/ultrachat_200k/default/train_sft` trains SFT on its `messages`,
   `tatsu-lab/alpaca` is Alpaca, and `mlabonne/FineTome-100k` is ShareGPT. A file none
   of these fits (`instruction` with `response`) is refused with the columns found and
   the `--columns` form that names them.

   A Hub dataset or a Parquet file gives every row of a column one shape, so a nested
   field (a `tools` schema's parameters, a tool call's arguments) carries every key any
   row has, the ones a row lacks as nulls, which a chat template would show. `actuator
   train` drops those nested nulls, as TRL's `remove_none_values` drops them. A recipe
   whose `transform.dataset` names a Hub dataset directly skips this step: `actuator run`
   passes its rows as the Hub gives them, nested nulls included, as TRL does.

   A row keeps its form's own TRL fields and every column outside TRL's own set: the
   formats' fields (`prompt`, `completion`, `chosen`, `rejected`, `label`, `messages`,
   `text`, `conversations`) and the fields of a prepared row (`input_ids`,
   `attention_mask`, `labels`, `completion_mask`, `assistant_masks`, `seq_lengths`,
   `image`, `images`, `chat_template_kwargs`, and DPO's and KTO's reference
   log-probabilities). The columns kept ride along to a reward and the scorer. Every
   other field of that set is left out, so that no trainer reads it as its own field
   (ultrafeedback's `messages` beside its pairs, Alpaca's `text`). Every column that is not part of the
   form the trainer trains on is named "not trained on" (one that rides along may still
   reach a reward): in `split.json`, the receipt and the data preview
   (`unused_columns`), on the web app's examples step, and in one comment line of the
   recipe. A `prompt`/`response` file is prompts alone, with `response` riding along
   and not trained on, so without `--reward` `train` asks you to name the columns to
   read (`--columns prompt=prompt,response=completion`).

   `--columns SRC=DST[,SRC=DST]` reads exactly the columns it names, each as one of
   `prompt`, `completion`, `messages`, `chosen`, `rejected`, `label`, `text`, `input`
   (a passage, joined after the prompt), the formats' own fields (`instruction`,
   `output`, `system`, `history`, `context`, `response`, `conversations`, `tools`), a
   reward's `answer`, `check` or `solution`, or as itself. Several columns joined by `+`
   become one text field, joined by a blank line in the order named
   (`--columns title+text=prompt,summary=completion`); a join into `messages`,
   `conversations`, `tools`, `history` or `label`, which hold turns, tools or a label, is
   refused. Every other column is not read and not kept. Among the named columns the
   same order picks one form per row, and
   another form's field is left out and named not trained on, even when it is named as
   itself (`ultrachat_200k`'s `prompt` beside its `messages`). A reward's column is kept
   only when the mapping names it as itself (`--columns question=prompt,answer=answer`).
2. **Splits them** by seed 0, over distinct rows, into training and unseen rows (10%
   held out unseen; 10% development rows too, only for `training.select_best`, which
   `--best` sets; `--unseen F` and `--dev F` set the two fractions, as
   `actuator data split` takes them), written to `RUN/data/` with `split.json`. Copies
   are told apart by the fields their form trains on only (a prompt-only row by its
   prompt alone), never by a riding `id`, `source`, `score` or reward column, so copies
   of one example land
   on one side; the written parts
   are read back by the form `split.json` records. When the run is judged on a
   probe pack or an lm-eval task, the training rows are checked against its test items
   by Tulu 3's criterion, on `--dry-run` too. A pack's item is its prompt; an lm-eval
   task's is the dataset field the task names for decontamination (`truthfulqa_mc1`'s
   question), else its rendered prompt, so a task that names none (MMLU's default, or
   one whose declaration is a template) is scored on its whole prompt (question and
   choices), and a question copied without its choices can fall below the line. An item counts as copied when more than
   half of its words (lowercased) lie in runs of 8 words it shares with one training
   prompt, a user turn or a row's `prompt` (a plain `text` row counts whole). Such a
   copy is refused before anything trains, naming every training row that holds one and
   up to ten items with how much of each is covered; the run directory, `split.json`
   included, is removed with the refusal (`actuator data split --eval` keeps its
   `split.json`, which records the largest share, `max_score`, and each copy,
   `matches`). The default judge, your own unseen rows, needs no check.
3. **Chooses** the method from the rows (`--goal auto`, the default: pairs train DPO,
   labelled answers KTO, prompts alone GRPO, anything else SFT; `--goal sft`,
   `preference` or `distill` asks for one), a model when `--model` is not given, and the
   engine. The model comes from the web app's list, `actuator/ui/models.json`, by one
   rule (`actuator/recipes/hardware.py`): on an NVIDIA GPU, the largest listed model
   whose estimated training peak for this recipe fits the card it trains on (the first
   visible card, which one process is pinned to; under `--gpus N`, the smallest of the
   first N), less the share of the card vLLM takes where GRPO generates with it beside
   the training; where the estimate cannot be made (padding-free batching without
   packing, say), or on a card that reports no memory, the smallest listed model; on an
   Apple Silicon Mac, the largest whose measured peak fits the Mac's memory; on the CPU,
   the smallest. A listed model whose fit rests on its weights alone, the estimate counting
   none of its activations, is listed and can be chosen, but is never the default: the
   default is the largest listed model whose fit is a full estimate or a measurement. The
   recipe's comment says which and why.
4. **Writes** `RUN/recipe.yaml`, every value with a comment saying where it came from
   and why; for every method and every model, a memory estimate
   ([the fit](#fit-a-model-to-your-gpu); printed
   first, as comment lines, with `-v` and `--dry-run`) fits what `train` chose: a
   per-device batch it wrote that
   would not fit the GPU (each GPU's share under FSDP2) becomes the largest of its
   divisors that fits, with gradient accumulation multiplied to keep the rows per
   optimizer step, down to the method's smallest batch; if none fits in 16 bits and you
   typed neither `--quant` nor `--full-finetuning`, it writes
   `--low-memory`'s levers (a 4-bit base, the 8-bit optimizer) and says so, and
   `--quant null` keeps 16 bits. A value you typed is never changed. Where the estimate
   cannot be made, the line says why. `--dry-run` prints the recipe and writes only the
   data split it names (`RUN/data/`), checked as above; it trains nothing.
5. **Runs it** exactly as `actuator run RUN/recipe.yaml --out RUN` would, on one GPU
   when several are visible (it prints which; `--gpus N` trains on N); on a terminal,
   one progress line shows the step and the time left (with `-v`, a line at a time with
   the loss, learning rate, speed and memory as well). Every
   run works this way: the `actuator` process downloads the model and
   measures the original model once (again under `--no-cache`), then trains in a
   process of its own; once that process has exited and given the GPUs back, it
   measures the trained model, applies the gate, exports and writes the receipt. The
   training rows are saved once, as `datasets` keeps them, under its own cache
   (`$HF_HOME/datasets/actuator/` by default), and a second run on the same rows reads
   them back; on the `unsloth` engine the rows may be tokenized again on a later run, since
   Unsloth's own tokenizing step can be cached under a new name in a new process.

`RUN` is `--out DIR` (a new or empty directory), or a new directory `train` names and
prints (`runs/<data>-<date>-<time>`). A refusal before training begins, at any step
above or in the run's own checks, removes what `train` wrote, so the same command works
again once the cause is fixed, except when, without `-v`, a vLLM server (`--vllm-mode
server`) stops before it is ready: that refusal points to the server's output in
`RUN/training.log`, so the directory stays. Once training has begun the directory stays, so a run
that diverged (its `metrics.jsonl`) or that the gate blocked (its receipt) can be read.

What `train` prints, and `actuator run`: by default a short account in plain words. First
(from `train`) a line as it reads the data and checks the run, which can take minutes when
it downloads a large Hub dataset. Before
it starts, the folder, the data (with how many examples are held back, when `train` or
`actuator data split` split it), the model, the kind of training with its length and where
it trains, and (from `train`) the recipe file; a note for each warning the data step
recorded (a revision it could not verify, columns not trained on) and (from `train`) for
each of its own (the data, the model or the teacher not pinned to a revision; rows not cut
to a length; the model held in 4 bits or the batch lowered to fit the GPU; and, on an Apple
Silicon Mac where a flag you typed, mlx-lm not being installed, or something in the run the
Mac's own engine cannot train keeps `train` off that engine, that it trains with TRL
instead, why, and what to do); then, once its
checks pass, a line as it gets the original model's scores, a line while the model loads
and the first training steps run, which the progress line then replaces (off a terminal,
that line and one more once the first steps are counted), and a line as it measures yours.
On a terminal the line for reading the data and the one for the original model's scores
end with `done` once that step is done; off a terminal each is written whole as the step
begins. At the end,
the result in a sentence, where training ended when it ended early, that the original
model's scores were reused from an earlier run when they were, with the command that
measures it again (after `actuator run`, `--no-cache`; after `train` or `resume`,
`actuator run RUN/recipe.yaml --no-cache --out <dir>`), what the result means when
the model is not exported and what to try, how many pairs ORPO shortened or left out when
it did, the model folder it saved (or, when the gate blocked the export, the folder it
kept, `RUN/export-native.scoring`, which `actuator export --export-anyway` exports:
[export it anyway](#export-a-model-the-gate-blocked)), and the next commands.
Without `-v`, the terminal shows only Actuator's own lines from `train`, `run` and `resume`:
what the programs the run starts write (the training process, step 5 above, and what
writes to it, a launch on several GPUs and vLLM; a vLLM server in server mode; the
processes that measure the original and the trained model and merge an adapter), the
libraries' messages, warnings and progress bars included, goes to one file in the run
folder, `RUN/training.log`, and in the `actuator` process itself no library's message or
warning is printed. This holds on a terminal, off one, and in a job the web app or the Job
API starts. A refusal or an error still prints its own sentence, and when one of those
programs ends badly, the terminal shows the last lines of that file, its path and
Actuator's sentence, and the file is kept. `export` likewise prints no library's message or
warning in its own process (`--torchao`'s progress bars still show there), and
`export --gguf` keeps its tools' output in a log of its own
([export](#export-and-chat)); `chat` prints the conversation and its own messages, and no
library's message or warning as it starts. `-v` prints every detail instead, as it
happens: from `train` the recipe with the reason for each setting and the memory estimate,
then a line as each of the run's stages ends until the trained model is measured, the full
report, and everything the training process and its libraries write. Each measurement, and
the merge, runs in a process of its own, whose output is printed only if it fails. No other
command hides what its libraries write.

The defaults it writes, each with its source in the recipe's comments:

- **LoRA** on every linear layer (alpha 32; rank 32 and dropout 0, or for SFT rank 16
  and dropout 0.05) at ten times TRL's full-fine-tuning learning rate (the "LoRA
  Without Regret" rule), for SFT, KTO and GRPO; DPO trains at Unsloth's rate, 5e-5, since
  ten times TRL's left the model where it was; `--full-finetuning` trains every
  weight instead ([full fine-tuning](#full-fine-tuning)). Distillation trains full weights.
- **TRL's own settings** for the method (sequence length, `beta`; DPO, ORPO, KTO and
  reward models train 2 rows per device with 4 accumulation steps, the batch of 8 Axolotl's
  preference examples and Unsloth Studio's default use, where TRL only inherits
  transformers' generic 8 per device; distillation's batch is its own,
  [below](#distillation-learn-from-a-teacher)), and a published warmup, scheduler and
  weight decay. SFT takes Axolotl v0.21.0's LoRA quick-start values instead (with the
  rank and dropout above): 4 examples per device, a length of 2048 tokens, a cosine
  schedule and no weight decay.
- **Loss on the answers only.** Conversations train on the assistant's turns wherever
  TRL has a training chat template for the model (`training.assistant_only_loss`
  undeclared; `true` requires it, `false` turns it off; the receipt records what ran).
  Prompt-completion rows train on the completion, TRL's default.
- **A length from your data.** Epochs compile to a fixed step count as
  `ceil(training rows / (per-device batch × accumulation × GPUs)) × epochs`, counting
  what TRL iterates (KTO: a preference pair as two rows; GRPO: each prompt's
  completions, whole batches only); the recipe's comment shows the arithmetic. A run
  of one step gets no warmup.
- **The engine and the speed and memory levers** wherever they run on this machine, with a comment
  saying why where they do not. The engine is `actuator`, Actuator's own, on an NVIDIA GPU for
  every method, on one GPU or [several](#two-or-more-gpus): TRL's trainer for the method with
  Actuator's fast path, whose parts (`fused_lora`, `fast_attention`, `fused_nf4`, `fused_norm`,
  `fused_loss`, `compile_layers`, `lean_step`) each run where they apply, the receipt saying
  which ran, and each switches off in `engine_args` (`--engine-args '{fused_lora: false}'`); `mlx` for SFT,
  DPO and GRPO on Apple Silicon with the `mlx` extra installed, where its own check accepts
  the recipe; `trl`, TRL as it is, otherwise or when you type `--engine trl`. `unsloth`
  (Unsloth's kernels under TRL's own trainers) is written only when you type
  `--engine unsloth`, and needs Unsloth installed ([install](#install)). Then vLLM for GRPO
  generation on CUDA with vLLM installed, where vLLM's copy of the model fits the share of
  the card it gets; the CUDA levers each named recipe sets (the table below).
- **The judge:** `preserve: [{probe: heldout, setpoint: no-regression}]` (`--eval`
  names another).
- `guardrails: [nan_halt]` (halts on a non-finite gradient; `[]` on the `mlx` engine,
  which nothing attaches to), `run.seed: 0`, `compute: local`.

Edit any of it and `actuator run RUN/recipe.yaml --out NEW`. The recipe records how
`train` composed it (`named_recipes`); once you change a key you typed, the receipt
keeps the names and clears the overrides (`reason: edited`).

### Fit a model to your GPU

```bash
actuator train my-data.jsonl --dry-run
actuator train my-data.jsonl --per-device-train-batch-size 2 --gradient-accumulation-steps 8
actuator train my-data.jsonl --quant null
```

Before anything downloads, `train` estimates the GPU memory the run needs, for any model.
For the layouts the estimate knows (Llama, Mistral and Qwen2), every term, the weights,
their gradients, the optimizer's state and the activations, comes from the model's
`config.json`. For any other model, the weights, gradients and optimizer state come from
the parameter count its weight files declare, and its activations are not counted. Either
way, a [4-bit checkpoint](#start-from-a-4-bit-checkpoint), and the experts of a
[mixture-of-experts model](#qlora-on-a-mixture-of-experts-model) under `--quant nf4`, count
as the 4 bits they are held in. From it `train` picks the model when you name none (step 3), lowers a batch
it wrote to one that fits and holds the base in 4 bits when 16 bits cannot fit (step 4), and
refuses before the download a run that fits at no batch. Where the estimate counts none of
the model's activations, `train` writes the method's smallest per-device batch, with
gradient accumulation raised so the rows per optimizer step are unchanged, and the recipe's
comment says why; such a model is listed and can be chosen, but is never the default
(step 3). `--dry-run` prints the recipe with the estimate and what it decided, and trains
nothing.

To decide yourself, type the value; a value you typed runs as typed.
`--per-device-train-batch-size` and `--gradient-accumulation-steps` set the batch,
`--quant null` keeps the base in 16 bits, `--quant nf4` or `--low-memory` holds it in 4 bits,
`--model` names the model, and [`--full-finetuning`](#full-fine-tuning) trains every weight.

### Full fine-tuning

```bash
actuator train my-data.jsonl --full-finetuning
```

`--full-finetuning` trains every weight of the model instead of a LoRA adapter. `train`
then writes no `lora:` and no `quantization:`, the method's own settings for full weights
(its full fine-tuning learning rate, not ten times it as under LoRA), and fits the batch to the full
weights with their gradients and optimizer state, which take far more memory than an
adapter; when they do not fit in 16 bits it lowers the batch and never switches to 4 bits,
and a run that fits at no batch is refused. The trained model is the whole model,
`RUN/export-native`, with no adapter beside it. It does not combine with a 4-bit base
(`--quant nf4`, `--low-memory`), a LoRA setting (`--lora-r` and the like), or
`--engine unsloth` or `--engine mlx`, which train an adapter only: each pair is refused
before anything is written. On an Apple Silicon Mac it trains through TRL rather than
mlx-lm. In the browser app it is Full fine-tuning, under How it learns. A recipe says the
same by leaving out `lora:`.

### QLoRA on a mixture-of-experts model

```bash
actuator train my-data.jsonl --quant nf4 \
  --model unsloth/gpt-oss-20b@30061408d1b88e5da5a2ca4583adc4ee93028781
```

A mixture-of-experts model keeps most of its weights in its experts, which transformers
holds as one stacked tensor per layer, not as linear layers. Under `--quant nf4` (QLoRA,
which `--low-memory` and the automatic 4-bit step of [the fit](#fit-a-model-to-your-gpu)
write too), every expert weight is held in 4-bit NormalFloat from the moment it loads, as
the linear layers are, so loading never holds the whole model in 16 bits; this holds for any
mixture-of-experts model transformers loads. A checkpoint stored in MXFP4, such as
gpt-oss's, loads by its own format: its experts are unpacked and held in 4 bits as they
load, and its linear layers stay in 16 bits. The adapter trains on the linear layers, as on
any model, the export merges it into the 16-bit base, and the receipt counts the expert
weights the run held in 4 bits. Under FSDP2, where several GPUs share the model, the experts
stay in 16 bits, and the run says how many and why.

### Start from a 4-bit checkpoint

```bash
actuator train my-data.jsonl \
  --model unsloth/Llama-3.2-1B-Instruct-bnb-4bit@fcecd050a91025151bbf518e41a5577c356efdce
```

A checkpoint saved in bitsandbytes' 4-bit format, such as Unsloth's `-bnb-4bit`
checkpoints, trains as QLoRA: the adapter trains on its 4-bit layers, and `train` adds no
quantization of its own. The export merges the adapter into the checkpoint's weights
restored to full precision by transformers' own `dequantize()`, so the trained model is a
full-precision model with no quantization config, and the original model is scored
restored the same way, so the verdict compares the two in one precision. The receipt names
the original as that 4-bit checkpoint, restored for scoring. A checkpoint in bitsandbytes
8-bit, FP8, GPTQ or AWQ is refused.

### A chat template from another model

`--chat-template OTHER` (`training.chat_template`) copies the chat template of `OTHER`, a
model id or a path, onto the model you train, for a base model with none; the gate, the
export and `actuator chat --compare` use it too.

A template whose tokens the model already has brings nothing new to train, so a LoRA run is
not refused for it. A base model can still hold those tokens without having learned them
(Qwen3-4B-Base does), and LoRA cannot teach it to tell them apart, so the trained model may
not stop. Use the instruct (chat) version of the model.

A template that brings tokens the model does not have is refused under LoRA unless the recipe
says what trains them, because an adapter's default layers leave the embedding layers out.
The refusal comes before any training, and before anything is spent with the default
`lora.targets`. Name the model's input and output embedding layers:

```yaml
training:
  chat_template: Qwen/Qwen2.5-0.5B-Instruct
lora_args:
  modules_to_save: [embed_tokens, lm_head]
```

or `--lora-args '{modules_to_save: [embed_tokens, lm_head]}'` on the command line (GPT-2's
layers are `wte` and `lm_head`; a reward model, which has no output layer, needs the input
layer alone). Both layers are then trained whole, so the run and its checkpoints are larger,
and the memory estimate counts them. [`--full-finetuning`](#full-fine-tuning) trains every
weight and needs no setting.

Naming the input embedding layer alone in `lora.targets`, such as
`targets: [q_proj, v_proj, embed_tokens]`, is refused before training on a model whose
embedding layers share one weight, since merging the adapter would change both. On a model
whose output layer is its own it runs as written, but trains only the input side, so the new
tokens' output rows stay as they were drawn when the template was copied and the model may
not learn to write them, its end token among them.

vLLM takes an embedding matrix of the checkpoint's size only, and a tied model's two
embedding layers only as the one weight they share. On the `actuator` and `trl` engines, a
run that generates with it (`training.use_vllm`) is refused before anything is spent where
copying the template changes that size, under LoRA and full fine-tuning alike, and before
training where a tied model's embedding layers train apart (`modules_to_save` naming either
or both). `--no-use-vllm` generates with transformers instead.

### Several datasets

```bash
actuator train mine.jsonl more.jsonl --mix-weights 0.7,0.3
```

Name several sources, files or Hub datasets, and `train` mixes them. Each source is
split, and checked against the judge's test items, on its own before they are mixed;
then rows are drawn from each in the proportions `--mix-weights` gives, as
`datasets.interleave_datasets` draws them (LLaMA-Factory's `interleave_probs`).
`split.json` records the mix as it came out (`mix`), and the receipt's `data` block
copies it.

### The data step on its own

```bash
actuator data validate my-data.jsonl --model Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
actuator data split my-data.jsonl --near-duplicates --out split
```

`data validate FILE` reads the rows as `train`'s first step does and says which form they
are and which methods train on them (`--method KIND` refuses unless that one does). With
`--model MODEL` (`owner/name[@revision]` or a model folder; it needs the `trl` extra) it also
shows the first normalized row—the row after the data step maps it into the form `train`
consumes—as that model's tokenizer lays it out for training on the `actuator`, `trl` and
`unsloth` engines: how many tokens it has, how many of them the loss trains on, and its text in
stretches marked `trained` or `not trained`. The template and the mask are the ones TRL's
trainer uses: on conversations, the assistant's turns, through TRL's training version of
the model's chat template where the model's own has no generation markers. A pair shows
its chosen and its rejected answer, and `--method` shows that method's layout
(distillation trains on every token of a conversation; ORPO trains the chosen answer's
prompt too, since its likelihood term covers the whole chosen sequence; reward trains a
sequence-level classifier from both full chosen and rejected sequences, prompts included,
so it has no LM token-label mask).

`data split FILE --out DIR` splits the rows as step 2 does, development rows held out too
(`--dev`, 0.1 unless given), with `split.json`; a recipe names `DIR/train.jsonl` as its
dataset ([ORPO](#orpo) does).
`--near-duplicates [THRESHOLD]` first leaves out every row that is a near copy of an
earlier one: a row whose set of words is at least THRESHOLD similar to an earlier row's
(Jaccard similarity, as datasketch's MinHash estimates it; 0.9 unless given), comparing
only what each row trains on. It prints how many rows it left out, and `split.json`
records which (`near_duplicates`).

### Named recipes and every key

A named recipe is a file of recipe keys with one line saying what it is for
(`actuator/recipes/named/`); `actuator recipes` lists them. `train` applies one length
(the one you name, else the default), then the other named recipes in the order you
name them, a later one's key replacing an earlier one's, then every key you typed with
its own flag (`--learning-rate 1e-4`, `--no-use-liger-kernel`; the value is read as
YAML, and `null` leaves the key out, a named recipe's value included, so its default
applies: `--eval-batch-size null` writes no `evaluation` block, and a comment says
so). A named recipe's key is written only
where the method takes it and where it can run here. The web app's Advanced fields are
the same keys. Both tables are generated from the named recipe files and the recipe
grammar's own descriptions:

<!-- generated: actuator/recipes/named markdown_table(); tests/recipes/test_named.py compares -->
| Named recipe | What it is for |
| --- | --- |
| `balanced` (default) | The default; one pass over your training rows (one epoch, Axolotl's default and the low end of Unsloth's 1-3), three for DPO and GRPO (TRL's own default), 50 steps on a container task set (TRL's own Harbor recipe), with vLLM and PyTorch's expandable memory segments where this machine runs them. |
| `best` | The longest training; three passes over your rows (Unsloth's guide 1-3 epochs), keeping the checkpoint that scores best on your development rows; it takes the most time. |
| `fast` | The shortest training, a first try (20 steps, a starting point, not tuned); on an NVIDIA GPU, Liger's kernels and padding-free batching too. |
| `low-memory` | Less GPU memory, so a larger model fits on one NVIDIA GPU; with any length. |

| Recipe key | Flag | `balanced` | `best` | `fast` | `low-memory` | What it is |
| --- | --- | --- | --- | --- | --- | --- |
| `budget.steps` | `--steps` |  |  | `20` |  | Optimizer steps the run trains for. A recipe states its length as steps or as epochs, never both. |
| `budget.epochs` | `--epochs` | `1` | `3` |  |  | Passes over the training rows. Compiled to a fixed step count from the row count: ceil(rows / (batch size × accumulation × processes)) × epochs, counting the rows TRL's trainer iterates (GRPO: each prompt's completions, whole generation batches only; KTO: a preference pair as two rows). `actuator train` writes the step count with that arithmetic; a recipe run as written compiles it when it is read, from its local dataset file. Not beside `training.packing`, whose pass length depends on the rows' tokens. |
| `quantization` | `--quant` |  |  |  | `nf4` | The base model held in 4 bits while a `lora:` adapter trains on it (QLoRA), a toggle. `nf4`: 4-bit NormalFloat through transformers' `BitsAndBytesConfig` with double quantization, computing in `training.dtype` (or `sft.dtype`) else bfloat16; CUDA and bitsandbytes only. `affine4`: mlx-lm's 4-bit affine quantization (`--quantize --q-bits 4 --q-mode affine`), beside `training.engine: mlx` only. The export merges the adapter into the unquantized base. This changes only the memory the base takes while the adapter trains. A model-load option, not a trainer argument, so it sits here rather than in `training:`. Refused where this machine cannot run it, before anything is spent. |
| `lora.r` | `--lora-r` |  |  |  |  | The adapter's rank (PEFT's `r`): larger trains more parameters and takes more memory. |
| `lora.alpha` | `--lora-alpha` |  |  |  |  | The adapter's scale (PEFT's `lora_alpha`); its update is weighted by alpha / rank. |
| `lora.dropout` | `--lora-dropout` |  |  |  |  | The share of the adapter's inputs dropped while it trains (PEFT's `lora_dropout`), from 0 up to but not including 1. |
| `lora.targets` | `--lora-targets` |  |  |  |  | Which layers carry an adapter (PEFT's `target_modules`): `all-linear` (every linear layer but the output head), or a list of module names such as `[q_proj, v_proj]`. |
| `training.learning_rate` | `--learning-rate` |  |  |  |  | The optimizer's learning rate (transformers' `learning_rate`). `actuator train` writes TRL's default for the method (for a reward model, TRL's reward example's), ten times it under LoRA (for DPO under LoRA, Unsloth's 5e-5); undeclared, a built-in test value (5e-4). 0 leaves the weights as they were (a neutral run). |
| `training.max_length` | `--max-length` |  |  |  |  | Tokens per example; a longer one is truncated. Beside `padding_free` without `packing`: on the `actuator` engine, undeclared, nothing is truncated; on the `trl` and `unsloth` engines TRL applies none, so a declared one is refused there. On GRPO, the longest sampled completion (TRL's `max_completion_length`). |
| `training.per_device_train_batch_size` | `--per-device-train-batch-size` |  |  |  |  | Examples per device in each forward pass (transformers' `per_device_train_batch_size`). |
| `training.gradient_accumulation_steps` | `--gradient-accumulation-steps` |  |  |  |  | Forward passes accumulated into one optimizer step (transformers' `gradient_accumulation_steps`). |
| `training.beta` | `--beta` |  |  |  |  | The method's own coefficient (DPO, KTO, ORPO, GRPO): undeclared, the trainer's default; refused beside a controller that writes `loss.beta`. |
| `training.distill_weight` | `--distill-weight` |  |  |  |  | The fixed weight of the teacher-fidelity KL on `distill`, for a run with no controller on `distill.weight`. |
| `training.packing` | `--packing`, `--no-packing` |  |  |  |  | TRL's `SFTConfig.packing` (several examples per sequence); `sft` only. |
| `training.optim` | `--optim` |  |  |  | `paged_adamw_8bit` | transformers' optimizer name (`adamw_torch_fused`, its default; `adamw_8bit`, `paged_adamw_8bit`: bitsandbytes' 8-bit state, paged to CPU memory under pressure). Checked against transformers' own list where it is installed, before anything is spent. |
| `training.gradient_checkpointing` | `--gradient-checkpointing`, `--no-gradient-checkpointing` |  |  |  |  | Recompute activations in the backward pass instead of keeping them; undeclared, TRL's default, which is on (TRL 1.14.2 `_BaseConfig`, `base_config.py:61`). |
| `training.activation_offloading` | `--activation-offloading`, `--no-activation-offloading` |  |  |  |  | TRL's activation offloading: the activations saved for the backward pass wait in CPU memory (`trl/models/activation_offloading.py`, on CUDA streams). Refused before anything is spent while the installed TRL is below 1.14.0: a stream race there corrupts the gradients (fixed by TRL PR #7195). |
| `training.padding_free` | `--padding-free`, `--no-padding-free` |  |  | `true` |  | Padding-free batching (TRL's `SFTConfig.padding_free`): each batch's rows joined into one sequence, so no padded position is computed; `sft` only. On the `actuator` engine it is for the model families the engine has its attention function for (refused for another, before anything is spent; the receipt names, part by part, what ran and why not): in any `dtype`, each row attends only to its own tokens and is first truncated to a declared `max_length` (undeclared, nothing is truncated). On the `trl` engine the model loads with a FlashAttention kernel for it, the attention TRL requires. On `trl` and `unsloth`, without `packing` the trainer runs TRL's own route, `max_length=None`: TRL 1.14.2 refuses padding-free beside a `max_length` without packing (`sft_trainer.py:1286-1291`) and truncates on that length alone (`:1669`), so a declared `max_length` is refused beside it, and on `trl` rows longer than the model's context are the user's to truncate. With `packing`, TRL's bfd packing is itself padding-free and keeps the length; on the `trl` engine the key then loads the FlashAttention kernel. |
| `training.use_liger_kernel` | `--use-liger-kernel`, `--no-use-liger-kernel` |  |  | `true` | `true` | Liger's Triton kernels, and a loss that never materializes the logits: Liger's fused cross-entropy on SFT on the `trl` engine, TRL's chunked log-probabilities on DPO and GRPO (TRL 1.14). transformers patches the model inside `train()`; ORPO gets the kernels only. On `training.engine: actuator` SFT takes Liger's layer kernels when the trainer is built and never Liger's loss: the loss is the engine's `fused_loss` or the one TRL's `loss_type` names (its default, chunked cross-entropy, does not materialize the logits either). With this switch on, DPO's per-token log-probabilities are the engine's `fused_loss` where it runs and TRL's chunked route where it does not. On every method a Liger kernel stays off where one of the engine's parts replaced what it patches: its RMSNorm where `engine_args.fused_norm` runs, its SwiGLU or GeGLU where `fused_lora` fused the model's MLPs, and, on DPO, its rotary kernel where `compile_layers` runs. |
| `training.engine` | `--engine` |  |  |  |  | Which engine trains the model. `actuator`: Actuator's own, what `actuator train` writes on an NVIDIA GPU: transformers loads the model, PEFT holds the adapter and TRL's trainer for the method trains it, with Actuator's fast path, each part a switch in `engine_args`; it trains every method `trl` trains and takes what `trl` takes, but `training.padding_free` only for a model family the engine has its attention function for, and `model_args.attn_implementation` only beside `engine_args: {fast_attention: false}`; each part runs on the model families the engine has it for, and the receipt names, part by part, what ran and why not. `trl`: TRL as it is, the reference, and what undeclared means. `unsloth`: Unsloth's kernels under TRL's own trainers (CUDA GPUs, each holding the whole model; SFT, DPO, GRPO, KTO, ORPO or a reward model on a LoRA adapter, guardrails but no controller), written only where you choose it. `mlx`: mlx-lm on an Apple Silicon Mac (SFT, and DPO, ORPO and GRPO through mlx-lm-lora, on a LoRA adapter, nothing attached). Whether this machine can run it is checked before anything is spent. |
| `training.use_vllm` | `--use-vllm`, `--no-use-vllm` | `true` | `true` | `true` |  | Completions are sampled with vLLM, much faster than with the model being trained (TRL's `use_vllm`): GRPO, and distillation with `distill_on_policy`. CUDA with vLLM installed, checked before anything is spent. |
| `training.vllm_mode` | `--vllm-mode` |  |  |  |  | Where vLLM runs: `colocate` on the training GPU, sharing its memory, or `server` (`trl vllm-serve` on the last GPU while the others train; Actuator starts and stops it). `async`, GRPO only, in one training process: the server as in `server` (two GPUs in all), generating the next batch while the current one trains, the overlap Axolotl's asynchronous GRPO runs when asked for (`async_prefetch`); TRL's correction for completions sampled by weights one step behind stays on (`vllm_importance_sampling_correction`, `grpo_config.py:920-921`), in its `token_truncate` mode, Axolotl's for this overlap, unless `trainer_args.vllm_importance_sampling_mode` names another; no `transform.environment` is played. Only with `use_vllm`; undeclared, TRL's default (`colocate`), which `actuator train` keeps unless you type `--vllm-mode`, but for GRPO under `--gpus 2`, where it writes `async` (the fastest of the three on two GPUs as measured) where one GPU holds the training. |
| `training.assistant_only_loss` | `--assistant-only-loss`, `--no-assistant-only-loss` |  |  |  |  | Train on the assistant's turns of conversation rows only, not on the user's (TRL's `SFTConfig.assistant_only_loss`). Undeclared, it is on for conversation rows wherever TRL has a training chat template for the model and off otherwise, as Axolotl and Unsloth do, and the receipt records which; `true` requires it (refused before anything is spent where TRL cannot); `false` trains on every token. Prompt-completion rows train on the completion only either way (TRL's `completion_only_loss`); framed as a user and an assistant turn for a model with a chat template, they count as conversation rows, so the receipt records assistant-only training as on, for the same tokens. SFT only. |
| `training.warmup_ratio` | `--warmup-ratio` |  |  |  |  | The fraction of the run's steps over which the learning rate rises from zero to its value (transformers' `warmup_steps` given as a ratio), from 0 up to but not including 1. |
| `training.weight_decay` | `--weight-decay` |  |  |  |  | How strongly each step pulls the trained weights toward zero, a guard against overfitting (transformers' `weight_decay`). |
| `training.lr_scheduler_type` | `--lr-scheduler-type` |  |  |  |  | How the learning rate moves after the warmup: `linear` decays it to zero, `cosine` along a cosine, `constant` holds it (transformers' `lr_scheduler_type`; the installed transformers' list is checked before anything is spent). |
| `training.select_best` | `--select-best`, `--no-select-best` |  | `true` |  |  | Score the development rows each epoch and keep the checkpoint that scored best rather than the last (transformers' `load_best_model_at_end`: the evaluation loss on SFT and DPO, the mean reward on GRPO), on the data step's split. |
| `training.early_stopping_patience` | `--early-stopping-patience` |  |  |  |  | Stop when the development rows' score has not improved for this many evaluations (transformers' `EarlyStoppingCallback`); the run keeps its step budget as the most it trains. Needs `select_best`, which scores them. |
| `training.save_steps` | `--save-steps` |  |  |  |  | Save a checkpoint every this many optimizer steps, into the run's `checkpoints/`, so a stopped run can resume (transformers' `save_steps`). Undeclared, none is kept but `select_best`'s. |
| `training.save_total_limit` | `--save-total-limit` |  |  |  |  | Keep only this many of `save_steps`' checkpoints, the newest (transformers' `save_total_limit`). |
| `training.resume_from_checkpoint` | `--resume-from-checkpoint` |  |  |  |  | A checkpoint directory to continue training from (transformers' `train(resume_from_checkpoint=...)`); `actuator resume` writes it. |
| `training.report_to` | `--report-to` |  |  |  |  | Where the run's metrics are also sent, by transformers' integration names (`trackio`, `tensorboard`, `wandb`, ...; one name, several comma-separated, or a list, as transformers' own `report_to` takes them). Undeclared, nowhere: nothing leaves this computer. |
| `training.qat_scheme` | `--qat-scheme` |  |  |  |  | Quantization-aware training: train the adapter on a base that simulates the quantized format it will be exported in, by Unsloth's scheme names (`int4`, `int8-int4`, `fp8-int4`, `fp8-fp8`, ...), one vocabulary on the `actuator`, `trl` and `unsloth` engines (torchao on `actuator` and `trl`). Checked against the engine before anything is spent. |
| `training.distill_on_policy` | `--distill-on-policy`, `--no-distill-on-policy` |  |  |  |  | Distillation on the student's own answers: the student samples, the teacher scores its tokens (TRL's `DistillationTrainer`, generalized JSD). Distillation only; it has no `distill_weight` (its loss is the divergence alone). |
| `training.chat_template` | `--chat-template` |  |  |  |  | A model id or path whose chat template is copied onto the trained model's tokenizer (TRL's `clone_chat_template`), for a base model with none; the gate and the export use it too. |
| `training.enable_thinking` | `--enable-thinking`, `--no-enable-thinking` |  |  |  |  | Switch a reasoning model's thinking on or off where its chat template has the switch (`enable_thinking`); undeclared, the template's own default. |
| `training.expandable_segments` | `--expandable-segments`, `--no-expandable-segments` | `true` | `true` | `true` |  | Let PyTorch's CUDA memory allocator grow its blocks instead of fragmenting memory (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, as Axolotl's CLI and Unsloth set it). CUDA only. |
| `training.device` | `--device` |  |  |  |  | The device to train on (`cpu`, `mps` for an Apple Silicon GPU, `cuda`), declared together with `dtype`. Undeclared, CUDA when present, else the CPU; `sft.device` is also accepted. |
| `training.dtype` | `--dtype` |  |  |  |  | The precision the weights train in (`float32`, `float16`, `bfloat16`), without the trainer's automatic mixed precision; declared together with `device`. `sft.dtype` is also accepted. |
| `evaluation.batch_size` | `--eval-batch-size` |  |  |  |  | How many examples the measurements before and after training score or answer at a time; undeclared, 8 (transformers' own evaluation default), or 1 for a model partly in this computer's memory. Lower it when a measurement runs out of memory. |
| `evaluation.samples` | `--eval-samples` |  |  |  |  | How many answers the held-out reward check samples per unseen row, with GRPO's own sampling; above 1 each row scores its mean reward, and pass@k is reported where every reward is 0 or 1. Undeclared, 1. |
| `transform.system_prompt` | `--system-prompt` |  |  |  |  | A system turn written into every row of the data step's split that has none, so training, the gate and the export see the same framing. `actuator train` writes it into the split (`split.json` records it); a recipe naming one runs only on a split that records the same text. |
| `trainer_args` | `--trainer-args` |  |  |  |  | Any other setting of the installed TRL config for this recipe's method, passed to it as written: `SFTConfig` (SFT and distillation), `DPOConfig`, `KTOConfig`, `ORPOConfig` or `GRPOConfig`; for example DPO's `loss_type: ipo` or GRPO's `num_generations`. A name the config does not have is refused with the closest names it does, and a setting a recipe key already makes is refused naming that key. Not on the mlx engine. |
| `lora_args` | `--lora-args` |  |  |  |  | Any other setting of PEFT's `LoraConfig` for the adapter, passed as written: for example `use_dora: true`, `use_rslora: true`, `init_lora_weights: pissa` or `modules_to_save`. A name `LoraConfig` does not have is refused with the closest names it does, and one `lora:` sets (`r`, `lora_alpha`, `lora_dropout`, `target_modules`) is refused naming that key. Needs `lora:`; not on the mlx engine. |
| `model_args` | `--model-args` |  |  |  |  | Any other argument of transformers' `from_pretrained` for the model, passed as written, as TRL's `model_init_kwargs` is: for example `attn_implementation`, `rope_scaling` or `trust_remote_code`. One Actuator sets (the dtype, the revision, the quantization, the device placement) is refused naming the key that sets it. Not on the mlx engine. |
| `engine_args` | `--engine-args` |  |  |  |  | The engine's own switches. Beside `training.engine: actuator`, the parts of its fast path, each true or false, on when absent: `fused_lora` (one hand-written forward and backward for each LoRA MLP and each LoRA attention projection), `fast_attention` (Actuator's attention function: torch's variable-length kernel for padding-free rows where the model and the run allow it, transformers' block-diagonal mask for the others, the receipt's `varlen_why_not` saying why; no padding mask on right-padded rows), `fused_nf4` (the 4-bit base weight decoded in one kernel launch for a forward that needs a gradient, and its backward, outside a compiled region; inside one, bitsandbytes decodes it), `fused_norm` (the final norm and each decoder layer's norms in one kernel launch forward and one backward in training mode, in place of transformers' or Liger's; in evaluation mode and inside a compiled region, transformers' own), `fused_loss` (SFT's cross-entropy, and DPO's per-token log-probabilities on TRL's chunked route, which `training.use_liger_kernel` selects, each with its gradient with respect to the hidden states computed together in the forward, up to 512 tokens at a time, in place of TRL's chunked cross-entropy and chunked log-probabilities, for a model whose output head does not train), `compile_layers` (one compiled region per decoder layer, installed where a training batch can hold more than one row and Liger's rotary kernel is not in the layers, which on DPO the engine takes off for the regions unless the layers are checkpointed and their MLPs fused) and `lean_step` (no metric work, host synchronisation or module walk inside a micro-batch, and, from the first step until training ends, no garbage-collection scan of the objects alive then); `{fused_lora: false}` switches one off. Each part runs on the model families the engine has it for, and the run's receipt names, part by part, what ran and why not. Beside `training.engine: unsloth`, any other argument of Unsloth's `FastLanguageModel.from_pretrained` or `get_peft_model`, passed as written (for example `load_in_fp8`, `float8_kv_cache` or `unsloth_tiled_mlp`); one Actuator passes is refused naming the key that sets it, and `modules_to_save`, `trainable_token_indices` and `target_parameters` belong in `lora_args`, which both engines read. |
<!-- end generated -->

### `trainer_args`: anything else TRL takes

```yaml
trainer_args:
  num_generations: 8
  vllm_gpu_memory_utilization: 0.5
```

`trainer_args` (on `train`, `--trainer-args '{num_generations: 8}'`) passes keys to
the installed TRL config of the recipe's method (`SFTConfig`, `DPOConfig`,
`KTOConfig`, `ORPOConfig`, `GRPOConfig`). Each name is
checked against that config's fields before anything is spent: an unknown one is
refused with the closest names, and a key Actuator already sets (the learning rate,
lengths, batch sizes, steps and epochs, the output directory, the seed, logging,
evaluation and saving, the `training:` toggles) is refused with the recipe key that
owns it.

## Read the result

| In `RUN/` | What it is |
| --- | --- |
| `recipe.yaml`, `data/` | The recipe that ran, and the data step's `train.jsonl`, `unseen.jsonl` and `split.json` (from `train`), with `dev.jsonl` beside `training.select_best`. |
| `metrics.jsonl` | One row per training log event: `step`, `max_steps`, `epoch`, `loss`, `learning_rate`, `grad_norm`, `tokens_per_second`, `elapsed_s`, `eta_s`, `memory_gib`, `eval_loss`, `reward` (`null` when absent), and `extra`: every other number TRL logs. |
| `completions.jsonl` | A reinforcement-learning run's sampled answers with their rewards, as TRL logs them. |
| `checkpoints/`, `stop` | Checkpoints every `--save-steps` steps, for `actuator resume`; the file `actuator stop` writes ([stop and resume](#stop-resume-and-checkpoints)). |
| `adapter/` | The LoRA adapter, saved before it is merged into the trained model (`export --adapter` copies it). |
| `receipt.json`, `receipt.json.sha256` | What the run did and measured, and the digest `explain` checks it against. Its stages (`flow`) start with `download`: the model, and the teacher when there is one, fetched at the pinned revision before anything is measured (a model given as a folder is recorded as a local folder). Its `data` block names the columns of your data that were not trained on (`unused_columns`, from `split.json`; rendered "not trained on", with the note that a reward may still read them). |
| `reference-*.json`, `final-completions.json`, `final-measurements.json` | The original model's measurement, and the trained model's answers and held-out and lm-eval measurements, hashed into the receipt. |
| `export-native/` | The trained model (a LoRA adapter merged in), written only when the gate does not block. |
| `export-native.scoring/` | When the gate blocks, the trained model it scored, kept under this name; `actuator export` exports it only with `--export-anyway` ([export it anyway](#export-a-model-the-gate-blocked)). |
| `audit.jsonl` | Every control decision, when control is attached. |
| `training.log` | Without `-v`: what the programs the run starts wrote (the training process and what writes to it, a launch on several GPUs and vLLM; a vLLM server in server mode; the processes that measure the original and the trained model and merge an adapter), the libraries' messages, warnings and progress bars included, and what the libraries in the `actuator` process printed while it downloaded, measured and exported, and for `train` while it read the data and checked the run; the terminal shows none of it. When one of those programs ends badly, its last lines and this file's path are printed ([what `train` prints](#train-in-one-command)). |

```bash
actuator explain RUN --plain     # plain sentences
actuator explain RUN             # the receipt, rendered
actuator explain RUN --json      # the receipt, explained, for scripts (actuator.brief/v1)
```

**Is it better?** The receipt's `heldout` block compares the original and the trained
model on the unseen rows (a seeded sample of 200 when there are more): the measure
(`nll`, how unlikely the model finds the row's own answer, lower is better; `margin`,
how much more it prefers the better answer of a pair; or `reward`, your reward on its
answer), the rows scored (`n`), on how many the trained model did `better`, `worse` or
the same (`ties`), the rows that could not be scored, left out of every count
(`unscored`), the exact one-sided sign test's `p_value`, the net share of rows better
(`delta`: better minus worse, over `n`) with its 95% range (`interval`, at
`confidence`), the `verdict`, and a few `examples`: an unseen prompt with the row's own
answer, the original model's and the trained model's. `explain --plain` says it in one
sentence; whether a change is real, an improvement or a drop, is read off that same
exact test, never off the range. The export is blocked only by a regression the test
finds significant (one-sided, at the 5% level); a smaller difference does not block,
and the sentence says it is too small to tell apart from chance.

| Gate verdict | Meaning |
| --- | --- |
| `certified` | Every `no-regression` check held on usable measurements. |
| `blocked` | A check found a regression the exact one-sided test calls significant at the 5% level; nothing is exported, and the trained model is kept ([export it anyway](#export-a-model-the-gate-blocked)). |
| `indeterminate` | A check could not be measured conclusively (for example, the original model scores zero on a probe pack); not certified, not blocked. |
| `not_applicable` | No `no-regression` check was declared; not certified, not blocked. |

Each `preserve` entry also reads `held`, `MISSED` or `UNMEASURABLE` (the measurement
cannot show the claim: the reference cannot show it, or a drop on the held-out rows
cannot be told apart from chance; not a pass). Before rendering, `explain` re-hashes every
evidence file the receipt lists, re-derives the audit log's hash chain and checks
`receipt.json` against its digest; a changed byte prints `MISMATCH` and exits 2. It
re-runs no measurement and does not re-hash the exported weights.

## SFT: learn from examples

```bash
actuator train examples.jsonl
```

Conversations, `prompt`/`completion` rows or plain `text` train TRL's `SFTTrainer`
(mlx-lm on a Mac's `mlx` engine, [below](#the-mac)). On a model with a chat template,
the rows `train` splits are framed by it (a prompt as the user's turn, an answer as
the assistant's), in training and in judging, as chat frames them; on a base model
with none, conversations are refused and other rows keep their text form. The trained
model is `RUN/export-native`. "Is it better?" uses `nll`: on each unseen
row, how likely the original and the trained model find the row's own answer
(conversations scored on the assistant's turns).

## Train on images

```bash
actuator train unsloth/LaTeX_OCR@4da395c8a0253f4f30983cf08f2480f9bafbd561 \
  --model unsloth/Qwen3.5-4B@3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636 \
  --system-prompt "Write the LaTeX representation for this image."
actuator chat RUN/export-native --image formula.png
```

Rows with images train a model that reads them, by SFT, through TRL's own vision path. A
row carries its images in TRL's own columns, `images` (a list) or `image` (one), and
`--columns photo=image` reads a column of another name as them. Each image is taken as
`datasets` gives it, from a Hugging Face dataset (named as in [step 1](#train-in-one-command))
or a Parquet file, or as the path of an image file, absolute or relative to the data file's
folder. Beside `messages`, or a `prompt` and `completion`, the images go, in order, before
the first user turn's text, or into each `{"type": "image"}` of a turn's content. Beside
plain `text`, as in a set of images and their captions or transcriptions (the example's
`image` and `text`), each row becomes a user turn holding its images with the text as the
answer, and `--system-prompt` gives every row the same instruction. The split in
`RUN/data/` holds each image's own bytes, so it is whole by itself. Name the model with
`--model`: `train` does not choose one for rows with images. `chat --image FILE` shows the
trained model a picture with your first message, and the browser app's chat takes one too.

## Preference pairs: DPO

```bash
actuator train pairs.jsonl
```

`prompt`/`chosen`/`rejected` rows train TRL's `DPOTrainer` (`--goal auto`, or
`--goal preference`; mlx-lm-lora on a Mac's `mlx` engine, [below](#the-mac)). Judged
by `margin`: on each unseen pair, how much more the model prefers the better answer to
the worse one.

## Labelled answers: KTO

```bash
actuator train labelled.jsonl
```

`prompt`/`completion`/`label` rows (`label` true or false) train TRL's own
`KTOTrainer`; a per-device batch below 2 is refused (KTO's loss pairs rows within a
batch). Judged by `margin`, each unseen row read by its label.

## ORPO

ORPO trains on the same pairs as DPO, with no reference model (TRL's `ORPOTrainer`,
`trl.experimental` in TRL 1.14). `train` does not choose it, so split the data and
write the recipe:

```bash
actuator data split pairs.jsonl --out pairs
actuator run orpo.yaml
```

```yaml
# orpo.yaml
model: Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
transform:
  kind: orpo
  dataset: pairs/train.jsonl
budget:
  epochs: 1
training:
  learning_rate: 1.0e-5          # TRL's ORPOConfig default, 1e-6, times 10 under LoRA
  max_length: 1024               # TRL's ORPOConfig default
  per_device_train_batch_size: 2 # 2 pairs at a time, 4 steps accumulated: a batch of 8, as
  gradient_accumulation_steps: 4 # Labonne's ORPO tutorial (Hugging Face blog) on a 24 GB L4
lora: {}
preserve:
  - probe: heldout
    setpoint: no-regression
report: runs/orpo
```

ORPO's loss reads the whole vocabulary's scores for both answers of every pair (Liger
gives it its kernels, not its fused loss), so 8 pairs of 1,024 tokens at once run
`Qwen/Qwen2.5-0.5B-Instruct` out of memory on a 24 GB card; 2 at a time with 4
accumulation steps trains the same batch of 8.

A recipe with no `training:` block trains at Actuator's built-in test values, sized for
the test model and not for a real one, so a real model declares its own. `heldout`
needs the data step's split beside the dataset (it reads `split.json`). Judged by
`margin`, as DPO.

TRL 1.14's ORPO trainer never shortens a prompt, so a pair could run past
`training.max_length`. Before it trains, each pair is bounded to that many tokens, counted
as the trainer counts them: an answer longer than its prompt leaves room for is
shortened, and a pair whose prompt alone fills the length is left out. The run prints how
many of each when there are any, the receipt records them (`training.pairs_shortened`,
`training.pairs_dropped`), and data whose every prompt fills the length is refused before
training.

## GRPO: prompts and a reward

```bash
actuator train prompts.jsonl --reward trl:accuracy_reward
```

Rows with a `prompt` and no answer train TRL's `GRPOTrainer` (mlx-lm-lora on a Mac's
`mlx` engine, [below](#the-mac)), with any other columns your reward reads
(`trl:accuracy_reward` reads `solution`). `--reward` (in the recipe,
`transform.reward`) is a comma-separated list, each entry with an optional `=weight`:

| Entry | Reward |
| --- | --- |
| `format-invariants`, `gsm8k-mini` | A shipped probe pack's deterministic rubric: a format pack checks the row's `check`, an exact-match pack its `answer`. |
| `trl:<name>` | A reward function TRL ships (`trl.rewards`): `accuracy_reward`, `reasoning_accuracy_reward`, `think_format_reward`; the first two need each row's `solution` and math-verify, which comes with the `trl` extra. |
| `path.py:function` | Your own function, called as TRL calls one: `function(prompts=..., completions=..., completion_ids=..., **kwargs)`, the row's other columns among the keyword arguments, returning one number per completion. |

The completions come in the prompts' form. On a model with a chat template, where the
rows `train` splits become chat turns (the instruct models `train` picks have one),
each completion is a list of one message, so its text is `completion[0]["content"]`;
on a model without one, each is the text. With `transform.tools`, TRL appends the tool's
result and the model's next turn to the completion, so the answer is the last message,
`completion[-1]["content"]` (TRL's own tools example scores it so). The held-out `reward` check calls your
function the same way:

```python
# my_rewards.py
def brevity(completions, **kwargs):
    return [-len(completion[0]["content"]) / 1000 for completion in completions]
```

For example `--reward "trl:accuracy_reward=1,my_rewards.py:brevity=0.2"`. A probe pack
cannot be both the reward and the judge.

Generation: the named recipes ask for vLLM (`training.use_vllm: true`, in TRL's default
mode, `colocate`: vLLM in the training process), and `train` writes it on an NVIDIA GPU
with vLLM installed where vLLM's copy of the model fits the share of the card it gets
(TRL's 0.3 of it, or Unsloth's 0.5 on the `unsloth` engine, unless
`trainer_args.vllm_gpu_memory_utilization` sets it); otherwise a comment says
why, and GRPO samples with the model being trained. `--vllm-mode server`, with at least
one GPU more than `--gpus`, has Actuator start vLLM's server (the command
`trl vllm-serve` runs) on the last visible GPU at 127.0.0.1:8000 (TRL's default port,
this computer only), train on `--gpus` of the others, and stop the server when training
ends, before the trained model is measured. With vLLM generating, a checkpoint that declares
an image-text class, Qwen3.5's for one, trains as that class, the one vLLM loads, so vLLM's
copy takes each step's weights; with tools or a container task set, it trains in the default
mode, `colocate`.
`num_generations` (completions per prompt) is TRL's default, 8, unless `trainer_args`
sets it; TRL's rules for the answers one step samples (whole groups of
`num_generations`, whole batches) are checked before anything is spent, each refusal
naming the numbers and the key that fixes them. Judged by `reward`: your reward on the
original and the trained model's greedy answers to the unseen prompts.

```bash
actuator train prompts.jsonl --reward gsm8k-mini --engine unsloth \
  --engine-args '{unsloth_vllm_standby: true}' --no-expandable-segments
```

On the `unsloth` engine, GRPO with vLLM can use Unsloth's Standby, its memory-saving mode,
in which vLLM's memory is freed while the trainer steps (`engine_args:
{unsloth_vllm_standby: true}` in the recipe). Standby needs PyTorch's expandable memory
segments off, which the named recipes switch on, so add `--no-expandable-segments`; a
recipe with both is refused, naming the two.

### Asynchronous GRPO

```bash
actuator train prompts.jsonl --reward trl:accuracy_reward --vllm-mode async
```

`--vllm-mode async` (`training.vllm_mode: async`) generates the next batch while the
current one trains: vLLM's server runs on the last GPU, as under `--vllm-mode server`, and
the model trains on another, so it needs two GPUs and vLLM. TRL's own importance-sampling
correction accounts for answers sampled by weights one step behind. `train` writes it when
you type it, and on its own under `--gpus 2` with vLLM, the fastest of the three ways two
GPUs train GRPO as measured. It keeps TRL's default there instead, `colocate` on both GPUs,
and the recipe's comment says why, where one GPU cannot hold the training, on the `unsloth`
engine, under `--fsdp-offload`, beside an environment or a container task set, or with
`trainer_args.vllm_importance_sampling_correction` off. A recipe with `async` trains in one
process beside the server, so `actuator run` runs it with no `--gpus`
([two or more GPUs](#two-or-more-gpus)). An [environment](#tools-and-environments) and a
[container task set](#tasks-in-containers) (each a `transform.environment`) train with GRPO's
own generation (`colocate`, the default, or `--vllm-mode server`). Under `async` the recipe
is refused when it is checked, before anything is spent: "training.vllm_mode: async beside
transform.environment: TRL plays a batch's episodes on pooled environment instances it
resets as it generates that batch (grpo_trainer.py:2447-2460), which a next batch generated
ahead would share. Use training.vllm_mode: server"

### Rewards from a judging model

```bash
transformers serve Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --host 127.0.0.1 --port 8001
```

```python
# judge.py
import json
import re
import urllib.request

JUDGE = "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
URL = "http://127.0.0.1:8001/v1/chat/completions"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # no proxy to this computer


def text(turns):
    return turns if isinstance(turns, str) else turns[-1]["content"]


def ask(question, reference, response):
    prompt = (
        f"Question:\n{question}\n\nReference answer:\n{reference}\n\nResponse:\n{response}\n\n"
        "Does the response reach the same final answer as the reference? "
        "Reply with one word: yes or no."
    )
    body = {
        "model": JUDGE,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 4,
    }
    request = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with LOCAL.open(request, timeout=60) as reply:
        content = json.load(reply)["choices"][0]["message"]["content"]
    words = re.findall(r"\b(yes|no)\b", content.lower())
    if not words:
        raise ValueError(f"the judging model answered {content!r}, not yes or no")
    return 1.0 if words[-1] == "yes" else 0.0


def correct(prompts, completions, answer, **kwargs):
    scores = []
    for prompt, completion, reference in zip(prompts, completions, answer, strict=True):
        response = text(completion)
        scores.append(ask(text(prompt), reference, response) if response.strip() else 0.0)
    return scores
```

```bash
actuator train openai/gsm8k/main/train@740312add88f781978c0658806c59bc2815b9866 \
  --columns question=prompt,answer=answer --reward judge.py:correct \
  --model Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775 --steps 20
```

Where no rule can check an answer, a reward function can ask another model. The first
command serves a judging model on this computer with `transformers serve`, which comes
with every install that trains (an installer user runs `actuator-env/bin/transformers`),
on port 8001, so 8000 stays free for the vLLM server of `--vllm-mode server`. Leave it
running until `train` prints its result: save `judge.py`, and run `train` from the same
folder in a second terminal.
`correct` is called as TRL calls every reward ([above](#grpo-prompts-and-a-reward)): for
each answer it sends the judging model the question, the dataset's own worked solution
(each row's `answer`, which `--columns` keeps) and the answer, and scores 1 when the
judge answers yes and 0 when it answers no (the last yes or no in its reply counts). An
empty answer scores 0 without asking; a reply with neither word stops the run with that
reply rather than counting as a wrong answer.
The verdict grades both models with the reward the run trained on: the original's and the
trained model's greedy answers to the unseen prompts each go to the judging model through
the same `correct`.
`--steps 20` keeps this first try short; without it the run trains three passes over the
rows, TRL's default for GRPO. The judging model's memory comes on top of the run's, and `train`'s memory
estimate does not count it. The receipt's `run` block names the reward (`reward`), the
file by its full path.

### Data from a model and a reward

```bash
actuator data generate gen.yaml --best-of 4 --reward gsm8k-mini --out best
actuator data generate gen.yaml --best-of 4 --reward gsm8k-mini --pairs --out pairs
actuator data filter prompts.jsonl --reward gsm8k-mini --out kept.jsonl \
  --model Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
```

```yaml
# gen.yaml
backend: transformers            # or ollama, with an Ollama model's name
model: Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
max_new_tokens: 512
prompts:
  - {prompt: "What is 37 times 43?", answer: "1591"}
  - {prompt: "How many legs do 12 spiders have?", answer: "96"}
```

`data generate SPEC --out DIR` has a model on this computer (loaded with transformers, or
an Ollama server's) answer the spec's prompts, and writes each answer as a
prompt-completion row to `DIR/generated.jsonl`, with `DIR/generation.json` recording how
(`--documents PATH`, with the `documents` extra, writes question-and-answer rows from
your documents instead). `--best-of N --reward SPEC` asks each prompt N times, scores the
answers with the reward (`--reward`'s grammar, scored as GRPO scores them; a prompt row
carries the columns its reward reads, such as `answer`) and keeps the best; `--pairs`
keeps the best and the worst as a preference pair for DPO, leaving out a prompt whose
answers all scored alike. A generation that writes no rows is refused (exit 2) with the
reason, and `generation.json` says `empty`: no answer from documents could be read as the
list of questions and answers asked for, or, with `--pairs`, every prompt's answers scored
alike. With `backend: transformers` and a model that declares a length and no rotary parameters
(GPT-2, OPT and the like), if any prompt leaves no room in that length for an answer, the command
is refused (exit 2) before the first answer is generated, saying how many do and quoting how the
longest ends.
With `--documents`, a text with no blank line is one piece, asked whole.

`data filter FILE --model MODEL --reward SPEC --out OUT` keeps the prompts GRPO can learn
from. It answers each prompt 8 times (`--samples K`) with GRPO's own sampling, scores the
answers with the reward, and keeps a prompt whose answers did not all score alike: a group
with equal rewards gives GRPO nothing to learn from. It prints how many prompts it kept of
how many, and how many it left out as always solved and as never solved, and records them,
with its settings, beside the kept rows in `OUT.filter.json`. With a model that declares a length
and no rotary parameters, if any prompt leaves no room in that length for an answer, the command
is refused the same way.

## Reward models

```bash
actuator train pairs.jsonl --goal reward
actuator train prompts.jsonl --reward rm:RUN/export-native
```

`--goal reward` trains a reward model with TRL's `RewardTrainer`, on the same pairs DPO
trains on: it learns to give the better answer the higher score (`transform.kind:
reward`). It is judged by `pairwise_accuracy`: on how many unseen pairs it scores the
better answer above the worse one. `RUN/export-native` is the reward model. It scores
answers rather than chatting, so `export` refuses the chat formats for it (`--gguf`,
`--ollama`, `--mlx`, `--torchao`, `--vllm`).

It then scores GRPO's answers: `rm:RUN/export-native` in `--reward` (or
`rm:owner/name@revision`, a reward model on the Hub, pinned as `--model` is), beside the
other rewards and with an optional `=weight`. No reward that asks a language model to
judge ships; your own reward function can ask one
([rewards from a judging model](#rewards-from-a-judging-model)).

## Tools and environments

```bash
actuator data split problems.jsonl --out problems
actuator run tools.yaml
```

```yaml
# tools.yaml
model: Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
transform:
  kind: grpo
  dataset: problems/train.jsonl
  reward: gsm8k-mini               # compares each answer's last number with the row's answer
  tools: my_tools.py:multiply
budget:
  steps: 100
training:
  learning_rate: 1.0e-5          # TRL's GRPOConfig default, 1e-6, times 10 under LoRA
  max_length: 512                # TRL's max_completion_length default
  per_device_train_batch_size: 8 # transformers' default: one prompt's 8 completions
lora: {}
preserve:
  - probe: heldout
    setpoint: no-regression
report: runs/tools
```

```python
# my_tools.py
def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a * b
```

GRPO can let the model call your tools while it answers, through TRL's own `tools=`.
`transform.tools` names them, comma-separated, as `file.py:function`; each is a plain
Python function with type hints and a docstring saying what it does and what each
argument is: the model reads its name, type hints and docstring to call it. The model's
chat template must be able to show a tool call; one that cannot is refused (TRL's own
check). Here the rows are `prompt` and `answer`, such as
`{"prompt": "What is 37 times 43?", "answer": "1591"}`.

`transform.environment: env.py:make_env` names an environment (TRL's
`environment_factory`, experimental in TRL): a function that returns an object whose
public methods are the tools. Its `reset()` starts each answer afresh (a string it
returns is added to the prompt), and an optional `get_reward()` scores the whole
exchange from the object's own state, beside `transform.reward`, which a GRPO recipe
still names. Tools and environments are your own code and run
as you, as reward functions do, and the receipt's `run` block names
them (`tools`, `environment`) beside the reward (`reward`).

## Tasks in containers

```bash
sh scripts/install.sh --source . --with-harbor
actuator train harbor:AdithyaSK/data_agent_rl_environment_train@4073bb9b817aba164d8697cbe504a646522cd07a \
  --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
```

A container task set trains GRPO on tasks the model works through inside a container of
their own, each task scored by its own tests (TRL's Harbor route). `harbor:` names the set:
a Hugging Face dataset, optionally `@revision`, or a folder on this computer, of tasks, each
a folder with an instruction, a container and tests. The tasks are the rows, so `train`
splits them into the tasks it trains on and unseen tasks, and their tests are the reward,
so no `--reward` is given. The verdict compares the original and the trained model on the
unseen tasks, by the rewards their tests give. It needs Linux, Docker installed and running,
and Harbor, which `--with-harbor` installs ([install](#install)). Run the first command
from the folder you cloned; where `actuator-env` already exists, give it a new folder with
`--dir` or delete `actuator-env` first ([update an install](#update-an-install)). A task set trains with
GRPO's own generation (`colocate`, the default, or `--vllm-mode server`), not
[asynchronous GRPO](#asynchronous-grpo).

The run removes every task container it started, however it ends: finished, refused, failed
or stopped with Ctrl-C. A task whose tests write no reward while the original or the trained
model is measured is refused, naming the task: its verifier wrote no reward. During training
the same task ends the run in an internal error (exit 3), as TRL's own trainer does. Docker
is named only when Docker or the task's container build is the cause.

## Distillation: learn from a teacher

```bash
actuator train examples.jsonl --goal distill \
  --model Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775 \
  --teacher Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

TRL logit distillation: the model's full weights train toward a frozen teacher at a
fixed `training.distill_weight` of 0.25 (a starting point with no published source) and
a temperature of 2.0. It trains one example at a time and accumulates 8
(`training.per_device_train_batch_size: 1`, `training.gradient_accumulation_steps: 8`),
so the effective batch is still 8, because its teacher-matching loss holds both models'
full-vocabulary outputs. `train` checks that the two tokenizers share a vocabulary before
it writes the recipe (it reads both configs and tokenizers, never weights; a refusal
removes what `train` wrote). It runs on the `actuator` and `trl` engines, and not under FSDP.
Judged by `nll`, as SFT.

`--distill-on-policy` (`training.distill_on_policy`) distills on the
student's own answers instead, through TRL's `DistillationTrainer`: the student answers
each row's prompt (sampling at TRL's temperature, 1.0), and the teacher scores its
tokens, with no `distill_weight`. Its rows are prompts, alone or with answers. Rows with
answers are judged by `nll`; prompts alone are judged by a reward, as GRPO's are:
`--reward`, else the one `train` picks from your columns. With neither, the run is
refused before anything is spent.

## Stop, resume and checkpoints

```bash
actuator train my-data.jsonl --save-steps 100
actuator stop RUN
actuator resume RUN --out RUN-2
```

`--save-steps N` keeps a checkpoint every N steps in `RUN/checkpoints/`
(`--save-total-limit K` keeps at most K, deleting the oldest; transformers' own
`save_steps` and `save_total_limit`). A checkpoint that was still being written when the run
ended does not count: the last checkpoint, below, is the last one written in full.

`actuator stop RUN` stops a running run and keeps what it has learnt: it writes
`RUN/stop`; the run looks for it every second and ends training when the step under way then
ends, and goes on as if it had finished, so the model is measured, judged and exported.
It works on the `actuator`, `trl` and `unsloth` engines. The `mlx` engine never reads
`RUN/stop`, so `actuator stop` refuses a run on it, which trains to its end.

Ctrl-C, in the terminal where `train`, `run` or `resume` runs, stops it. While training
runs it says that it is stopping (on several GPUs, that this can take up to a minute),
unless training ends the moment it is told to: training is told to stop, and ended if it
still runs a minute later; on several
GPUs any other Ctrl-C is ignored, since ending it sooner could leave a training process
running, and otherwise a second Ctrl-C ends it at once; a vLLM server the run
started is then stopped within 30 seconds. It then prints where training was (not begun,
begun with its first steps not yet counted, the step it reached, or after training, before
the result was written), what was kept (the
run folder, and its last checkpoint with that checkpoint's step when there is one) and what
to run next: `actuator resume RUN` for a folder `train` or `resume` wrote; for a recipe of
your own (`actuator run`), the `resume_from_checkpoint` to set under its `training:`; after a
`resume` stopped before its first checkpoint, `actuator resume` of the run it resumed; with
no checkpoint, the same command again, with `--out` set to a new folder when the old one can
no longer take a run (`--save-steps N` keeps a checkpoint every N steps); and once the run
had ended, `actuator explain RUN --plain`. Nothing more is measured, judged or exported. It then
ends at once, as a program stopped by Ctrl-C does (a shell reads exit status 130); a dry
run (`--dry-run`) prints nothing and exits with status 130. Where a run's output goes to a
program the same Ctrl-C ends (`tee`, say), the run prints nothing and ends as the
[exit code](#exit-codes) 141 says; a dry run there still exits with status 130. To stop and
keep what the run has learnt, use
`actuator stop RUN` instead.

`actuator resume RUN` continues a run that was killed or crashed. It trains in a new
run directory (`--out DIR`, by default `RUN-resumed` beside RUN) from RUN's recipe as
it ran, RUN's split and its last checkpoint (transformers' `resume_from_checkpoint`,
written into the new recipe as
`training.resume_from_checkpoint`). RUN itself is never written, so its evidence stays
as it was. By default `resume` prints one line saying which run it resumes and from which
step, then the short account `run` prints; `-v` prints the recipe it writes and every
detail.

`--best --early-stopping-patience N` ends training once the development rows' score has
not improved for N evaluations in a row (transformers' `EarlyStoppingCallback`); the
best checkpoint is kept, and the receipt says at which step training stopped.

## Track a run

```bash
actuator train my-data.jsonl --report-to '[trackio]'
trackio show
```

`--report-to` (`training.report_to`, a list) sends the run's metrics to the trackers
transformers works with, by their names there (`trackio`, `tensorboard`, `wandb` and
others). It is empty by default, so nothing is sent. trackio and TensorBoard come with
the `track` extra ([install](#install)); trackio keeps its runs on this computer
(under `~/.cache/huggingface/trackio`, or `$HF_HOME/trackio`), and `trackio show` opens
its dashboard. Whatever the setting, `RUN/metrics.jsonl` holds every number TRL logs
(the ones beyond its twelve columns under `extra`), and a reinforcement-learning run
writes its sampled answers with their rewards to `RUN/completions.jsonl`.

Actuator also sets `DO_NOT_TRACK=1` in every process it starts, unless you set it
yourself; vLLM and the Hugging Face libraries read it and send no usage reports. One cost, until kernels 0.18 can be pinned (transformers 5.15 accepts kernels
below 0.17): with it set, kernels 0.16 cannot check the publisher of the Hub's FlashAttention
kernel (kernels issue #926), so on the `trl` engine an online run cannot load padding-free
batching; set `DO_NOT_TRACK=0` for that run to load it (and unset `HF_HUB_DISABLE_TELEMETRY`
or `DISABLE_TELEMETRY` if you set either yourself). Padding-free batching on the `actuator`
and `unsloth` engines does not load that kernel and is unaffected.

## The web app

```bash
actuator ui
```

`actuator ui` is `actuator serve --open`: it serves the web app and the local Job API
on 127.0.0.1:8765 (loopback only, one user) and opens the browser. Each job gets its
own directory under `~/Actuator`, a folder you can see in your home folder; the
`ACTUATOR_HOME` variable moves it, and `--root DIR` sets it for one server. It prints
three lines, and a fourth when no browser opens the web app (below):

```text
actuator ui: http://127.0.0.1:8765/  jobs in <home>/Actuator  (Ctrl-C stops)
actuator ui: to open it in a browser, open this file: file:///.../runtime/serve-<pid>-open.html
actuator ui: or paste this address into a browser on this computer (it holds this server's key, so keep it to yourself): http://127.0.0.1:8765/?token=<key>
```

(`actuator serve` prints the same lines, each beginning `actuator serve:`.)

Every request needs the key the server makes each time it starts, as Jupyter Server's
does. A browser gets it from the file on the second line, which `--open` opens, so the
key is never on a command line; where the browser cannot open that file (WSL2, a
remote desktop, a snap browser), paste the address on the third line; on a remote machine,
connect with the port forwarded (`ssh -L 8765:127.0.0.1:8765 you@machine`) and paste it
into your own browser. A page
without the key says these ways in. The key's two files, `serve-<pid>.json` (for a
program, which sends `Authorization: Bearer <key>`) and `serve-<pid>-open.html`, only
you can read; they sit in a per-user folder on this computer's own disk (Linux
`${XDG_DATA_HOME:-~/.local/share}/actuator/runtime`, macOS
`~/Library/Application Support/Actuator/runtime`) and are removed when the server
stops. The jobs folder holds job data only, wherever `--root` puts it.

If you set `BROWSER`, `actuator ui` opens the web app with the browser you name there and,
if that fails, with the other browsers Python finds, one that runs in the terminal
included. Without `BROWSER`, it opens your computer's own browser and never starts one that
runs inside the terminal (`w3m`, `lynx`, `links`, `elinks` or `www-browser`). Where no
browser opens the web app (over SSH to a machine with no graphical browser, say), it prints
a fourth line: paste the address on the third line into a browser on this computer, or
connect from your own computer with the port forwarded, as above. The server prints no line
for a request it answers, one it refuses for a missing key or an unknown address included;
it still prints an error of its own, and a request it cannot read.

The page has a sidebar: **New Model**, **Runs**, **Chat** and **Models**, then **Settings**
and a **…** menu (Open Recipe File…, Run Search…, Run Workflow…, Check This Computer, and
Show Every Setting, which opens every Customize and shows each field's recipe key and flag).
While a job runs, the sidebar shows it with its progress and the time left. Until anything
has run, the page opens on **This computer**: its graphics card, memory and free disk,
which listed models it can train, and whether Ollama is installed, then Make Your First
Model; after that it opens on **Runs**, every run with its model and status, and Remove
for a finished one.

**New Model** has three steps, Examples, Starting model and Train, with Back, Next and, on
the last, Start Training.

1. **Examples** ("What should your model learn from?"): A file (CSV, JSONL, JSON or text;
   Parquet only in the [desktop app](#the-desktop-app), since a browser cannot send one),
   Documents (PDF, Word, Markdown or text files, which a model on this computer turns into
   questions with answers), Hugging Face (search the datasets by name and choose a Part and
   a Split, pinned to the dataset as it is today, or type a dataset id and Read It), Have a
   model write them (a model in Ollama, or one downloaded, answers each request you type:
   Write the Examples, then Train a Model on These Examples), or Paste them (plain text, one
   example per line). A file can also be dropped on the step, and Used before lists the
   examples earlier runs read. The examples are read at once, as `train` reads them: how
   many, of what kind, how many carry images, the first rows, and the columns not trained on.
   Customize holds "Which column is which?": a column for each field (the first three shown,
   the rest under More fields), Columns kept as they are (a column a way of scoring answers
   reads, not trained on) and Check These Columns; and the shares set aside to check the
   result and to pick the best checkpoint. It opens by itself when Actuator cannot tell
   which column holds what. As with `--columns`, a mapping reads only the columns it names,
   and a column chosen for two fields is named before anything is sent.
2. **Starting model** ("Which model should it start from?"): Let Actuator choose
   (recommended), which names the model `train` picks for this computer; a listed model,
   each tagged Fits, Fits with Use less memory, Too big for this computer (not offered) or
   Not checked, and Downloaded when its weights are on this computer; or Search Hugging Face
   models (those that hold safetensors weights; another model's id can be typed under
   Customize) and Use This Model, which then says the memory it is estimated to take to train
   and that it is already on this computer, with its size in the download cache, or else how
   large its download is and whether it fits the free disk. Only the weights count: a model of
   which this computer holds small files such as its `config.json` and no weights is a
   download. A gated model shows Sign In to Hugging Face and Choose Another. Customize has Another model
   (a Hugging Face id or a model folder) and Models already on this computer (those whose
   weights are here), each to Use or Remove.
3. **Train** ("Ready to train"): the examples, with how many it learns from and how many it
   sets aside; the model; and the memory it is estimated to take beside the graphics card's.
   How long? offers Quick try, Balanced and Thorough, and Use less memory shows where the
   model fits only with it. The run is checked as `actuator train --dry-run` checks it; a
   refusal shows here, in the words below, and Start Training waits until it is fixed.
   Customize shows Settings, Recipe file or Command. Settings has How it learns (Read from
   the examples, or one way to learn, and [Full fine-tuning](#full-fine-tuning)), How answers
   are scored, Teacher model, Judge it on, Graphics cards, Keep the model in the computer's
   memory (`--fsdp-offload`) and Also (Use less memory), then one field per recipe key, in
   groups (Length, Memory, Speed, Quality, Adapter, Saving, and Settings passed straight to
   the libraries), each saying once the run is checked the value `train` set and why. Recipe
   file and Command show the recipe `train` writes and the command that runs it, with Copy
   the Recipe and Copy the Command.

Start Training opens the run, under these tabs:

- **Progress**: each stage in plain words (Downloading, Checking the original model,
  Training, Checking the trained model, Saving it), then the step and the time left, the
  loss, speed and memory, and the loss curve; in reinforcement learning, Answers it wrote
  while training. While it trains, Stop and Keep stops it and keeps what it has learnt, and
  Cancel Training stops it without saving its model; a run cancelled, or stopped when
  Actuator closed, offers Resume.
- **Is it better?**: the verdict (Better at your examples, About the same, Worse at your
  examples, Too few examples to tell, or No change), the plain sentences, the count of
  examples better, the same and worse, examples side by side (the answer in your examples,
  the original model's and your model's), The numbers behind it, Ask Both Models Your Own
  Question, and The whole report. For a model that did not pass the check, it says that it
  was not exported and is kept.
- **Try it**: chat with the model, as below.
- **Use it**: Use your model in other apps, with a Name in Ollama and a Size (Small, or Full
  size), then Add to Ollama, or Save the File for Other Apps, which LM Studio opens; its
  Customize has More file types, Importance matrix and Your own converter. For a model that
  did not pass the check it says that Actuator held it back and kept it, and offers Export
  It Anyway, which opens the same export
  ([export it anyway](#export-a-model-the-gate-blocked)).
- **Details**: the run's folder, its command, what it printed, its decision records and the
  full account.

A finished training run also offers Train Again with Changes: the recipe it ran, to change
and train from.

When something cannot go ahead, the page says so in its own words: a headline (Not enough
memory, This model needs permission, Which column is which?, ...), what happened and what to
do, naming the model and the examples you chose, and one button per remedy: Use Less Memory
(or another named recipe), Set a setting to a value, Choose Another Model, Choose Other
Examples, Choose How Answers Are Scored, Sign In to Hugging Face, or Have a Model Write
Them. On a run's Progress the Use, Set and Choose buttons read Train Again: …, and start New
Model from that run with the remedy applied. Its Details hold what the command line said and
any command to run in a terminal.

**Chat** talks to a model trained here, chosen by its run, or, under Customize, Another
model folder. A model that reads images takes An image (optional) with a message. Compare
with the original has the model the run started from answer each message too, beside yours;
it is off in a conversation with an image. Start a New Conversation, beside Send here and on a
run's Try it, clears the turns and any picture, keeps the message being written and the settings,
and cannot be used while an answer is awaited; it is needed once a conversation fills the length
of a model held to one ([chat settings](#chat-settings-and-thinking)). Customize holds
Instructions for the model, the
Thinking switch where the model's chat format has one (it starts as the run trained it, else
as the chat format sets it), Creativity, and Longest answer, in tokens, the last two empty
for the model's own ([chat settings](#chat-settings-and-thinking)). The model stays loaded between turns, and a
turn is refused while a job runs or waits to run, so the job has the memory it needs.

**Models** lists every starting model in the download cache, a partly downloaded one
included, with its size and how many models trained here started from it, to Remove, and your
models, to Chat with. **Settings** has
General (Show every setting), Storage (the Runs folder and the Models folder, changed by starting Actuator with
`actuator ui --root DIR` or `HF_HOME=DIR actuator ui`, or in the desktop app), Accounts (a
Hugging Face access token: Save Token, Sign Out), Offline (`HF_HUB_OFFLINE=1 actuator ui`,
or Work offline in the desktop app) and About. **Open Recipe File**, **Run Search** and
**Run Workflow** run a YAML file, by its path or with its text pasted, as `actuator run`,
`actuator search` and `actuator run-workflow` do.

The routes are the [Job API v0 contract](api/job-api-v0.yaml).

### The desktop app

```bash
sh desktop/build.sh
```

The desktop app is the same page in a window of its own, which starts the server for you.
`desktop/build.sh` builds it on your computer and publishes nothing: on a Mac the disk image
for Apple Silicon, on Linux the Debian package for x86_64 (which names its maintainer from
`DEBFULLNAME` and `DEBEMAIL`, as Debian's own tools do, else from your user and host names),
in `desktop/dist/`; it needs uv and npm. The first time it starts, it installs the Actuator it carries. Removing
the app leaves three folders: `~/Actuator`, with your jobs; the platform data folder (Linux
`${XDG_DATA_HOME:-~/.local/share}/actuator`, macOS `~/Library/Application Support/Actuator`),
which holds the Actuator it installed, its logs, the app's own data and the uv, Triton and
CUDA caches; and the Hugging Face cache. On Linux it also leaves the certificate store that
Chromium-based apps share, which the app makes if this account has none; other apps use it.

## Export and chat

```bash
actuator chat RUN/export-native
actuator export RUN/export-native --gguf --out DIR [--quant TYPES] [--imatrix] [--ollama NAME]
```

`chat` talks to a model directory (a run's `export-native`, or any with a chat
template): one reply per line you type, an empty line ends it; `--json` answers one
turn (`{"messages": [...]}` on stdin, `{"message": {...}}` on stdout). It needs the
`trl` extra.

`export --gguf` converts with the llama.cpp converter the installer placed: for a
quantized type (`q4_k_m` by default) at the weights' own 16-bit type (the converter's
`--outtype auto`, so bf16 stays bf16), then `llama-quantize` to each type `--quant`
names ([every type, and the other formats](#quantize)); for `--quant f16` alone and no
`--imatrix`, straight to f16 with no quantizing. It checks the GGUF before publishing
it into the new or empty `DIR` and writes an Ollama `Modelfile` beside it. An export that
fails leaves `DIR` as it found it, so the same command can run again, unless it had already
written some of several types, which the refusal names, or `--ollama`'s `ollama create`
failed after every file was written: the files stay in `DIR`, and the refusal names the
command to run once Ollama is running.
`--ollama NAME` runs `ollama create NAME -f Modelfile` when `ollama` is on `PATH` (its
output shown only if it fails) and ends with `ollama run NAME`; without Ollama, the
files stay and `export` says how to install it. The converter's, `llama-imatrix`'s and
`llama-quantize`'s own output goes to `DIR.export.log`, a file beside the folder, not in it,
written afresh by each export; `export` prints one plain line per step, the files it wrote
and the next command, and when one of those programs fails or writes no valid file, the end
of its output and the log's path. `-v` streams their output as they run instead, with each
file's sha256. With several types, each is
`model-<type>.gguf` with its own `Modelfile-<type>`, and `--ollama NAME` makes one
Ollama model per type, `NAME:<type>` (`NAME:<tag>-<type>` when NAME has a tag), as the
Ollama library names its own. Without the installer's toolchain it
refuses with the install command; `--converter "COMMAND"` runs your own converter
instead (the command that runs llama.cpp's `convert_hf_to_gguf.py` in its own
environment).

### Chat settings and thinking

```bash
actuator chat RUN/export-native --no-thinking
actuator chat RUN/export-native --temperature 0.7 --max-tokens 512
```

By default `chat` answers as the model was trained: with the model's own generation
settings (its sampling, and its longest reply, at least 1,024 tokens) and, for a reasoning
model, the thinking setting its run trained with (`training.enable_thinking`), else its chat
template's own. `--thinking` and `--no-thinking` turn thinking on or off where the chat
template has the switch (refused where it has none), `--temperature` sets the sampling (0
always gives the most likely reply) and `--max-tokens` the longest reply. A model that declares
a length and no rotary parameters (GPT-2, OPT and the like) is held to that length: a reply is
cut to what the conversation leaves of it, and a conversation that fills it ends in a sentence
that says to start a new one, or send a shorter message: the command ends, exit 2, in the
terminal and with `--json`, and the app refuses that turn. A model with rotary parameters (Llama,
Qwen, Gemma and most others), or that declares no length, is held to none. `--compare`, which
has the model the run started from (or one you name) answer each message too, gives both models
the same settings and answers greedily unless you give `--temperature`. Your model loads from
its folder as it is; given alone, `--compare` loads the model the run started from with what the
run's receipt records of it (its revision and tokenizer, the run's load options, `model_args`,
and the chat template the run cloned, where it cloned one), so a base model trained with a
template can be compared. The browser app's chat has a
Thinking switch for a model that has one, starting where its run trained it.

### Export a model the gate blocked

```bash
actuator export RUN/export-native.scoring --export-anyway --gguf --out my-model-gguf
```

When the gate blocks a run's export, the run keeps the model it trained: the weights the
gate scored, as `RUN/export-native.scoring`, and a LoRA run's adapter, as `RUN/adapter/`,
the same disk a run that passed takes. `actuator export` and `actuator push` refuse that
model; `actuator export` with `--export-anyway` writes it in any of its formats, says that
the gate blocked it, and leaves `blocked-export.json` beside the files saying so. The run's
receipt still says the gate blocked it. In the browser app, a blocked run's page offers
Export It Anyway.

## Quantize

```bash
actuator export RUN/export-native --gguf --quant q8_0,q5_k_m,q4_k_m --imatrix --out my-model-gguf
actuator export RUN/export-native --torchao SCHEME --out my-model-torchao
actuator export RUN/export-native --vllm W4A16 --out my-model-vllm
actuator export RUN/export-native --mlx --q-bits 4 --out my-model-mlx
actuator export RUN/export-native --adapter --out my-adapter
```

`export` writes one format at a time:

- `--gguf`, for Ollama, LM Studio and llama.cpp. `--quant` takes any of
  `llama-quantize`'s type names, several at once, all from one conversion: `q8_0`,
  `q6_k`, `q5_k_m`, `q4_k_m` (the default), `q3_k_m`, `q2_k`, the `iq` types such as
  `iq4_xs` and `iq3_xs`, or `f16`. `--imatrix` first measures which weights matter most
  on the run's own training rows (llama.cpp's `llama-imatrix`), and `llama-quantize`
  uses that importance matrix to quantize them more carefully. Before converting,
  `export` checks the model's vocabulary, its chat template, the free disk and the
  `--ollama` name, so a problem is named before the minutes a conversion takes. For a
  run's `export-native`, each file is then judged against the 16-bit conversion on the
  run's unseen rows (llama.cpp's `llama-perplexity`), in `quantized.json` beside the
  files: the mean KL divergence (`kld_mean`), the change in perplexity (`delta_ppl`),
  how often the most likely next token agrees (`top_token_agreement`) and the rows
  scored (`rows`).
- `--torchao SCHEME`: torchao's quantization, a checkpoint transformers loads again.
  SCHEME is one of six of `training.qat_scheme`'s names (Unsloth's scheme names): `int4`,
  `int8`, `fp8-fp8`, `nvfp4`, `mxfp8` or `cactus`. It refuses the other three: `fp8-int4`
  needs Meta's mslk kernels, which no Actuator install carries, and this install's torchao
  (0.18) cannot save its 4-bit weights into a checkpoint; `int8-int4` (and its other name,
  `phone-deployment`) is Unsloth's scheme for phones, which also quantizes the embeddings
  and separates the output layer from them, and Unsloth does that to the model it trained,
  while this export quantizes the saved model. A run trained in one of those three still
  exports to GGUF and to the six. The export of a run trained with quantization-aware
  training (`--qat-scheme`) defaults to that run's own scheme. torchao comes with the
  installer on an x86_64 Linux machine with an NVIDIA GPU.
- `--vllm SCHEME`: llm-compressor's formats for serving with vLLM, named by its schemes
  (`W4A16`, `W8A8`, `FP8_DYNAMIC`). llm-compressor runs in its own environment, which
  `sh scripts/install.sh --source . --with-llmcompressor` makes, run from the folder you
  cloned; where `actuator-env` already exists, give it a new folder with `--dir` or delete
  `actuator-env` first ([update an install](#update-an-install)). `export` ends by naming
  the next command, `vllm serve DIR`. On a supported CUDA GPU, vLLM's sampler compiles a FlashInfer
  kernel as the engine starts, with the CUDA toolkit FlashInfer finds (`CUDA_HOME`, else
  `CUDA_PATH`, else the one whose `nvcc` is on `PATH`, else `/usr/local/cuda`). The
  selected compiler must support the flags emitted by the installed FlashInfer; for
  example, CUDA 12.4 rejects
  its `--compress-mode=size` flag. Prefer pointing `CUDA_HOME` at a compatible toolkit
  already installed on the machine, which keeps the default FlashInfer sampler without
  installing anything. Blackwell (compute capability 12.x) additionally needs CUDA 12.9
  or newer to target the card. If no compatible toolkit is available, switch vLLM's
  FlashInfer sampler off (`VLLM_USE_FLASHINFER_SAMPLER=0`), at the cost of that native
  sampler optimization. `evaluation.vllm` starts the same engine.
- `--mlx [--q-bits 4|8]`: an MLX model for an Apple Silicon Mac (mlx-lm's own
  conversion), which `mlx_lm.generate --model my-model-mlx --prompt "Hello"` runs.
- `--adapter`: the LoRA adapter alone (`RUN/adapter/`), far smaller than the whole
  model, for a run trained on one. The adapter names its original model by the Hub
  repository id (`owner/name`), or, when you gave the model as a folder, by that folder's
  path on this computer, as PEFT records it. Where the run's chat template changed the size
  of the embedding matrix and the adapter trained an embedding layer (`lora_args.modules_to_save`,
  or `lora.targets` naming it), it does not load onto the original as it is: the original needs
  the same template copied onto it first, or use the trained model itself (`RUN/export-native`);
  what `export` prints says what to load. A run with `transform.merge_back` keeps no
  `adapter/`, because its gate judged the blend, so export its full model instead.

## Share on the Hugging Face Hub

```bash
hf auth login
actuator push RUN/export-native --repo you/my-model
```

`push` uploads the model to the Hugging Face Hub repository `--repo` names, private
unless you add `--public`, with a model card written from the run's receipt. `push RUN`
pushes the same `export-native`; a folder `export` wrote is pushed as it is, with no
card. It needs a Hugging Face token that can write (`hf auth login` asks for one).

## Merge models

```bash
actuator merge merge.yml --out merged --data rows.jsonl
```

```yaml
# merge.yml: mergekit's own format, as mergekit takes it
merge_method: slerp
base_model: Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
models:
  - model: Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
  - model: Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987
parameters:
  t: 0.3
dtype: bfloat16
```

`merge` runs mergekit on your configuration unchanged, with any of its methods
(`linear`, `slerp`, `ties`, `dare_ties` and the rest), then judges the merged model
against each model that went in, as `train` judges a trained one, with a receipt for
each: on the `format-invariants` pack, or with `--data FILE` on rows of your own. The
merged model is `merged/model`, and the verdict against each input `merged/against-1`,
`merged/against-2` and so on (`actuator explain merged/against-1` reads one); chat with
the model and export it like any model directory. It needs the `merge` extra
(mergekit).

To blend a trained model back toward the original, add `merge_back` to the recipe's
`transform:`, for example `merge_back: {method: slerp, weight: 0.5}` (`linear`,
`slerp`, `ties` or `dare_ties`), and run it again:
`actuator run RUN/recipe.yaml --out NEW`. The gate then scores the blend, and the
receipt names it.

## Remove refusals

```bash
sh scripts/install.sh --source . --with-heretic
actuator abliterate Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --out no-refusals
```

`abliterate` runs heretic, a separate program in its own environment, on the model. The
first command makes that environment: run it from the folder you cloned, and where
`actuator-env` already exists, give it a new folder with `--dir` or delete `actuator-env`
first ([update an install](#update-an-install)). heretic finds the direction in the model's activations that its refusals follow and
removes it from the weights, choosing how much by trying settings that lower the
refusals while keeping the model close to the original (its own description:
"co-minimizing the number of refusals and the KL divergence from the original model").
Actuator then judges the result against the original: on the `format-invariants` pack,
and with `--data FILE` on rows of your own too. Beside the verdict it reports the
refusal rate on its own `refusals` pack, a fixed set of prompts scored by a fixed rule,
before and after, and the KL divergence from the original; the refusal rate never
blocks, on this run or any other. The model is `no-refusals/model`, heretic's settings
and study are in `no-refusals/heretic`, and the verdict is in `no-refusals/against-1`.
Chat with the result and export it like any model directory.

## Two or more GPUs

```bash
actuator train my-data.jsonl --gpus 2
actuator run RUN/recipe.yaml --gpus 2 --out NEW
actuator train my-data.jsonl --gpus 2 --fsdp-offload
```

GRPO with vLLM is the one exception: for it `train --gpus 2` writes
`training.vllm_mode: async` where the run can take it ([asynchronous GRPO](#asynchronous-grpo)
says where it cannot), which trains in one process beside vLLM's server on the second GPU, so
that recipe runs again as `actuator run RUN/recipe.yaml --out NEW`, with no `--gpus` (with
`--gpus 2` it is refused, naming the fix). Otherwise `--gpus N` runs the training under
`accelerate launch --num_processes N` with TRL's own configs (`trl/accelerate_configs/`): `multi_gpu.yaml` (DDP) when the memory
estimate says the model trains on one card, `fsdp2.yaml` (FSDP2) when it does not, and
DDP with the reason printed when there is no estimate. Before the download it compares
each GPU's share with the smallest card: under FSDP2 the weights, gradients and optimizer
state divided by the processes, plus what every process holds whole (activations, the
loss, the layers FSDP2 gathers whole, the GPU runtime, and a constant 2.07 GiB per GPU,
fitted to measured FSDP2 runs, for what those terms do not count). A value you declared that does
not fit runs as written, after one line naming the batch and accumulation that keep the rows
per step and fit, `--low-memory`'s figure and `--fsdp-offload` (no figure: its estimate came
out below the measured peak; under a typed `--fsdp-offload` the line gives no figures at
all); a run whose share does not fit at any batch is refused, naming only the
remedies this machine's memory checks admit. `--fsdp-offload` asks for FSDP2
whatever the estimate, with the model's parameters kept in CPU memory while it trains
(accelerate's `--fsdp_offload_params`), so training fits where it would not on the GPUs
alone, at some cost in speed. Its loss goes through the model's output head, because the
head's weight stays in CPU memory until the head runs: SFT defaults to TRL's plain `nll`
loss when `trainer_args.loss_type` is absent or null, refuses an explicit `chunked_nll`,
and keeps safe explicit choices such as `nll` and `dft`; `train` leaves
`training.use_liger_kernel` off, and a recipe that sets it is refused. Where chunking or
fusion would otherwise avoid full-vocabulary logits, a batch of long rows therefore uses
more GPU memory for the loss. The measurements before and after training place the model
on the GPUs first and the rest in this computer's memory, more slowly; a model the two
cannot hold together is refused, before the download where the memory estimate reads it,
else when its measurement runs out of memory. It needs
`--gpus` 2 or more, and a recipe on `unsloth` is refused. On the `actuator` engine each
process installs the fast path under DDP; under FSDP2, which shares the model, its parts stand
aside and the receipt says so. The `unsloth` engine trains under DDP only, each process
importing Unsloth first, as one process does.
More than the visible GPUs is refused. The recipe does not change: the global batch is
the per-device batch × accumulation × processes, and `train` counts the processes when
it compiles epochs to steps. A launch of your own on more than one process
(`accelerate launch ... -m actuator.cli run RECIPE`, or `torchrun`) is refused before
anything is spent, pointing to `actuator run RECIPE --gpus N`: Actuator starts the
processes itself, so the trained model is measured once training has given the GPUs
back. Without `--gpus`, a run on a machine with several visible GPUs
trains on one of them (`CUDA_VISIBLE_DEVICES` set to the first, which it prints), so
transformers does not spread one process over all of them; with `--gpus N` and more
visible, it trains on the first N, the cards the memory rule sized.

Under `--gpus N` the training is `accelerate launch`'s N processes, after the download
and the original model's measurement (as for every run, above): process 0 alone decides
each control step and broadcasts it, and writes the trained model for the final
measurement (under FSDP2 a LoRA run gathers its adapter alone, which a child of the launching
process merges into the base once the training processes have exited; a full finetune is
gathered whole); every process applies the same decision, a
halt included. A refusal in process 0 is printed by the launching process, exit 2.
The measurements before and after training load the model on one GPU. A model whose
weights that one cannot hold is placed by transformers' `device_map="auto"`: the run's GPUs
first, each keeping a tenth of its memory free as working room, and what they cannot hold in
this computer's memory, never on disk (lm-eval's Hugging
Face backend's `max_cpu_memory` placement), so a model only FSDP2 or a 4-bit base can train is
measured whole, more slowly where part of it waits in this computer's memory; such a model
is measured one row at a time unless `--eval-batch-size` is declared (lm-eval's default batch),
the trained model at the original's batch, and the receipt records the placement and the
batch. One the GPUs and this computer's memory cannot hold together is
refused ([when it refuses](#when-it-refuses)). The receipt records the number of processes and
accelerate's launch type (`training.world_size`, `training.distributed_type`, and under
FSDP `training.fsdp_version`). Refused by
name before any model work: the `unsloth` engine under FSDP2; DeepSpeed; distillation
under FSDP; a full-weight run with a frozen reference (DPO or KTO without `lora:`, GRPO
with `training.beta` above 0) under FSDP's rank-0 loading (train a LoRA adapter, or
launch DDP); FSDP version 1 with control attached; mid-run probe scoring under FSDP; a
recipe that needs the calibration passes; and Apple Silicon (accelerate has no
multi-process MPS). `search` is refused under a launcher.

That cross-GPU measurement is the Transformers route. When `evaluation.vllm: true` is
actually used by an `lm-eval:<task>` check, lm-eval's vLLM backend loads the model on the
first selected GPU alone (tensor parallelism is not configured), so the preflight requires
the measurement to fit that card. Use a smaller model or a larger first GPU, or switch
`evaluation.vllm` off to let Transformers spread the measurement across the selected GPUs;
adding GPUs alone does not change this vLLM limit.

## The Mac

```bash
actuator train examples.jsonl
```

On Apple Silicon with the `mlx` extra (the installer's choice), SFT, DPO and GRPO run
on the `mlx` engine (ORPO too, in a recipe that declares `training.engine: mlx`). For
SFT, mlx-lm's own LoRA command trains in a child process with the loss on the answer
(a conversation's last reply), its reports become `metrics.jsonl` rows (with no tokens
per second: mlx-lm counts only the answer's tokens), and the adapter is fused back
into Hugging Face weights that the gate scores with transformers, as for any engine.
DPO, ORPO and GRPO train through mlx-lm-lora in a child process
too, fused back the same way; it holds a second copy of the base as the reference, and
samples GRPO's answers itself, without vLLM. `--quant affine4` trains the adapter on a
4-bit copy of the base (mlx-lm's own quantization: QLoRA on the Mac) and fuses it onto
the 16-bit base. mlx-lm frames every row but plain text with the model's chat template,
so on a model without one `train` writes the `trl` engine for any other rows. Nothing
attaches to the `mlx` engine: the recipe gets `guardrails: []`, and a controller, a
guardrail or `nf4` beside `mlx` is refused. `actuator stop` does not reach it either,
so a run on `mlx` trains to its end. KTO, reward models and distillation, and any
method on `--engine trl`, train on the Mac's GPU through PyTorch's MPS
(`training.device: mps`, `training.dtype: float32`, the precision MPS reproduces at a
fixed seed).

## Recipes by hand

```bash
actuator validate my-recipe.yaml
actuator run my-recipe.yaml --out RUN
```

`validate` parses strictly (an unknown key is refused), compiles, matches the backend's
declared capabilities and checks packs, without loading a model; its report says
`incomplete` for what only a live run can check. `run` writes into a new or empty
directory and never resumes or overwrites one (`--new-run-id NAME` branches into
`REPORT/NAME`; [`actuator resume`](#stop-resume-and-checkpoints) continues a run in a
new one); `--no-cache` re-measures the original model instead of reusing its
cached measurement. Starting points: [`recipes/examples/`](../recipes/examples/).

| Field | Requirement or default |
| --- | --- |
| `model` | Required: `owner/repo@revision` or a local path (an unpinned Hub id resolves to `main` on the day, with a printed note). |
| `transform` | Required: `kind` (`sft`, `dpo`, `kto`, `orpo`, `grpo`, `distill`, `reward`) and `dataset`; `reward` for GRPO, with `tools` and `environment` ([tools](#tools-and-environments)); `teacher_model` and `temperature` for distillation; `merge_back` ([merge](#merge-models)). |
| `budget` | `steps`, or `epochs` (compiled to steps from a local dataset's rows). |
| `preserve` | At least one entry: a `probe` (`heldout`, a probe pack, or `lm-eval:<task>`, which needs the `eval` extra) and a `setpoint` (`no-regression`, `within N% of reference`, or an absolute, relative or band form). `no-regression` entries are the gate. |
| `training` | Every trainer setting and toggle (the generated table above). |
| `lora` | A LoRA adapter: `r` 32, `alpha` 32, `dropout` 0, `targets: all-linear` by default (`lora: {}`); SFT, DPO, KTO, ORPO and GRPO. |
| `quantization` | `nf4`: a 4-bit base under `lora:` (CUDA and the `cuda` extra). |
| `trainer_args` | Keys passed to TRL's config (above). |
| `evaluation` | How the measurements run: `batch_size` (`--eval-batch-size`: the run's own measurement at that batch; undeclared, 8, or 1 for a model partly in this computer's memory, and the receipt's `numerics.batch_size` records the one used), `samples` (`--eval-samples`) or `vllm: true` (the `lm-eval:<task>` checks on lm-eval's vLLM backend instead of its transformers one, both models measured alike; the receipt's `run.evaluation_vllm` says so; Linux with an NVIDIA GPU and the `vllm` extra; on any supported CUDA GPU, see [`--vllm`](#quantize) for the compatible compiler prerequisite; Blackwell additionally needs CUDA 12.9 or newer), alone or together, or a whole profile: the engine version, device, dtype, new tokens, and `batch_size` for batched greedy generation. |
| `controllers`, `guardrails` | [Control](#control-optional); both empty by default, which trains with control omitted (the receipt records `control: omitted`). |
| `report` | Required: the run directory. |
| `run` | `id` (from `report`) and `seed` (0). |
| `probe_scores` | Optional: score the preserved packs every N steps into `probe-scores.jsonl` (needs a probe pack in `preserve`). |
| `compute`, `cost_ceiling` | `compute`: `local` only. `cost_ceiling`: optional (`max_usd` and `max_hours`), checked and carried in the compiled recipe; nothing reads this key, so it stops no run. |

## Control (optional)

A recipe declares controllers and guardrails; with neither, the run trains with control
omitted. Controllers attach on the `actuator` and `trl` engines, guardrails on those and
`unsloth`, and nothing on `mlx`. Each controller climbs a ladder: `off`;
`shadow` (decisions recorded, nothing applied); `guard` (guardrails may halt the run;
the controller's writes are withheld); `active` (writes applied within the declared
bounds and slew). The example is
[`anchored-dpo.yaml`](../recipes/examples/anchored-dpo.yaml): DPO with a feedback loop
on hidden-state drift, held at `guard`, and a separate `no-regression` gate.

| Controller field | Default or rule |
| --- | --- |
| `law` | `pi` (velocity-form PI: each tick moves the knob by `k_p·(e_t − e_{t−1}) + k_i·e_t`) or `p`; there is no derivative gain. |
| `mode` | `shadow`; `off`, `shadow`, `guard` or `active`. |
| `knob` | `anchor.lambda`. |
| `bounds` | `[0.0, 5.0]`: authority bounds, never an operating point. |
| `gains` | Optional `k_p` and `k_i`. Omitted, calibration identifies them (bounded PRBS excitation, an RLS fit, the SIMC rules) and the run is refused when the plant-ID gate fails. |
| `model_tolerance` | How closely an identified plant model must predict every recorded step before an `active` loop may steer with it. Undeclared, it comes from the qualification run (below); refused beside declared `gains`. |

A calibration that cannot identify the gains ends the run before training, with exit 2 and
one sentence: the run folder keeps that sentence, with the reason and the last check's
reading, in `refused.txt`, and the calibration's audit under `calibration/`. Nothing is
trained or exported, and there is no receipt. The two examples that declare no gains,
[`anchored-dpo-loss.yaml`](../recipes/examples/anchored-dpo-loss.yaml) and
[`anchored-sft-loss.yaml`](../recipes/examples/anchored-sft-loss.yaml), can end this way as
pasted.

A `no-regression` entry may not also be a controller's sensor: steer on one entry, gate
on another. An unqualified sensor caps its controller at `guard`. To qualify one on
this model: run with `--qualify-every N`, which writes paired samples to
`qualification-samples.json`; declare that file, pinned by its digest, on the preserve
entry (`qualification: {path, sha256}`, written out below) in the next run; the gate then
needs |ρ| ≥ 0.7, p ≤ 0.05 and at least 11 checkpoints on first differences, measured on this
recipe's model; with it passed, `mode: active` is allowed, still subject to the leverage
classification and the plant-ID gate. Nothing promotes itself. A sampling run of S steps
takes a checkpoint at steps 0, N, 2N and so on below S (the file lists them as `steps`), so
11 checkpoints need N no larger than (S − 1) ÷ 10: `--qualify-every 1` for a 12-step recipe
such as the example, `--qualify-every 10` from 101 steps.

```bash
actuator run my-recipe.yaml --qualify-every 10 --out qualify
actuator run my-recipe.yaml --out RUN
```

Between the two commands, the preserve entry that names the sensor pins the file by its path
(a relative one is read from the folder the run starts in) and its digest, written `sha256:` and then 64 hex
characters: the `sha256` that `qualify/receipt.json` lists for `qualification-samples.json`
in its `evidence`, or `sha256:` before the hex `sha256sum` prints for the file.

```yaml
preserve:
  - probe: gsm8k-mini
    setpoint: within 3% of reference
    sensor: probe.drift/mse
    qualification:
      path: qualify/qualification-samples.json
      sha256: sha256:<the 64 hex characters>
```

The qualification run (the first command) also measures each loop's `model_tolerance`:
three times the sample standard deviation of the step-to-step changes in the loop's sensor
readings over the run, written into `qualify/qualification-samples.json` by controller id.
A loop with fewer than three readings, or readings that never change, gets none, and the
run says why. Declare that file on the preserve entry, pinned as above, set the loop's `mode: active`, and
run again (the second command): a loop whose gains are identified takes its tolerance from
the file, a `model_tolerance` declared on the controller governs instead, and a loop with
neither is refused before anything is spent.

`actuator watch RUN` (or `run --live`) follows the audit log as it is written.
`python -m actuator.contract.simdemo --out DIR` walks the whole ladder on a simulated
plant, labelled as a simulation.

## Commands

| Command | What it does |
| --- | --- |
| `actuator ui` | `serve --open`: the web app in your browser. |
| `actuator train DATA [DATA ...]` | Write a recipe from data (one source or several, `--mix-weights`; and optionally a model and a goal), then run it. |
| `actuator recipes` | List the named recipes. |
| `actuator run RECIPE` | Run a recipe to a receipt; `--gpus N`, `--fsdp-offload`, `--live`, `--out`, `--new-run-id`, `--no-cache`, `--qualify-every N`. |
| `actuator validate RECIPE` | Strict parse, compile, capability match and packs, without a model. |
| `actuator explain DIR` | Check a receipt's, workflow qualification's or search's evidence, then render it (`--plain`, `--md`, `--json`). |
| `actuator watch DIR` | Follow a run's audit log as it is written. |
| `actuator stop RUN` | Stop a running run and keep what it has learnt (every engine but `mlx`). |
| `actuator resume RUN` | Continue a killed run from its last checkpoint written in full, in a new run directory (`--out`). |
| `actuator chat MODEL_DIR` | Talk to a model directory (`--image`, `--compare`, `--thinking`, `--temperature`, `--max-tokens`). |
| `actuator export MODEL_DIR --out DIR` | One format: `--gguf` (`--quant`, `--imatrix`, `--ollama NAME`), `--torchao`, `--vllm`, `--mlx`, `--adapter`; `--export-anyway` for a model the gate blocked. |
| `actuator push MODEL_DIR --repo NAME` | Upload to the Hugging Face Hub, private unless `--public`. |
| `actuator merge CONFIG.yml --out DIR` | Merge models with mergekit, then judge the result (`--data`). |
| `actuator abliterate MODEL --out DIR` | Remove refusals with heretic, then judge the result (`--data`). |
| `actuator serve` | The Job API and web app on 127.0.0.1:8765 (`--open`, `--port`, `--root`, by default `~/Actuator`). |
| `actuator data {validate,split,generate,filter}` | [The data step on its own](#the-data-step-on-its-own) (`validate FILE [--model MODEL]`, `split FILE --out DIR [--columns ...] [--eval PACK] [--near-duplicates]`); rows from a model and prompts kept by a reward ([`generate`, `filter`](#data-from-a-model-and-a-reward)). |
| `actuator eval MODEL_DIR --pack PACK --device D --dtype T` | Score a saved model with probe packs. |
| `actuator search SPEC --out DIR` | Trials of a recipe over a declared space, chosen on development items and judged once on unseen ones (`search` extra). |
| `actuator init KIND NAME`, `actuator packs list` | Scaffold a pack; list and verify installed packs. |
| `actuator run-workflow`, `import-native-run`, `workflow-template`, `lock` | [Native workflows](native-workflows.md). |

`actuator COMMAND --help` gives each command's flags. `train`, `run`, `resume` and `export`
print a short account by default; `-v` prints every detail instead: for `train`, `run` and
`resume` the full report and a line as each of the run's stages ends until the trained model
is measured (and for `train` and `resume`
the recipe),
for `export --gguf` the converter's and the quantizer's own output as they run, and for all
four the libraries' notices (a measurement's or the merge's only where that process fails).
Without `-v`, `train`, `run` and `resume` keep what the
programs the run starts write in `RUN/training.log`, and `export --gguf`
keeps its tools' output in `DIR.export.log`, because llama.cpp's converter and quantizer
print a line for every tensor of the model; `--vllm` and `--mlx` show their tool's own
output as it runs, with or without `-v`, and `--torchao`, which runs in `export`'s own
process, shows its progress bars, and with `-v` its messages and warnings too.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | The command completed. For `run`, read the gate rather than treating 0 as certification; for `run-workflow`, the final artifact qualified; for `search`, the chosen run beat the base recipe on the unseen items. |
| `2` | Refused (the reason is printed), the gate blocked the export, a workflow or search said `not_qualified` or `failed`, or `explain` found the evidence changed. Parser errors also exit 2. |
| `3` | Actuator itself failed: exactly 3. The verdict is unknown; the traceback is printed (without `-v`, a crash in the training process, a measurement or the merge shows the last lines of the run's `training.log`, which holds that program's whole output, and that file's path). A training process ended by a signal from outside has no traceback: a line says so. |
| `4` | Completed, verdict indeterminate (`run-workflow`, `search`, and `explain` on their directories): a workflow admitted with its evaluation pending, or a search that chose nothing. |
| `130` | You stopped a run of `train`, `run` or `resume` with Ctrl-C: what was kept and how to continue are printed ([stop and resume](#stop-resume-and-checkpoints)), and the process ends as any program Ctrl-C stops does, which a shell reads as 130. A dry run (`--dry-run`) prints nothing and exits with status 130. |
| `141` | Actuator found that the program reading its output had gone, for example `head` once it had its lines, a pager you quit, or a `tee` the same Ctrl-C ended: it writes nothing more to that output and ends as any program whose reader left does, which a shell reads as 141. While `train`, `run` or `resume` is training, the run is stopped first, as Ctrl-C stops it; one started with `run --live` can go on, and so can one where Actuator ignores Ctrl-C (a background job in a script), which Actuator then leaves unmeasured. Where something Actuator runs that writes to the same output meets it first, that reports it in its own way instead. |

## When it refuses

Every refusal is one sentence with the next action, exit 2, before anything is spent
where it can be:

- **Out of GPU memory:** before the download, a run the memory estimate says will not fit
  prints the batch that would and proceeds as written, and one that cannot fit at any
  batch is refused. Then: a smaller model, `--low-memory`, shorter examples
  (`--max-length`) or a smaller batch (`--per-device-train-batch-size`); out of memory
  while the model is measured, a smaller measurement batch (`--eval-batch-size`; a model
  partly in this computer's memory is already measured one row at a time). On a
  Mac, the same without `--low-memory`, whose 4-bit base needs an NVIDIA GPU.
- **A model too large to measure or to write here:** the measurements before and after
  training place the model on the GPUs the run uses and the rest in this computer's
  memory; a model they cannot hold together is refused before the download, with both
  sizes, where the memory estimate reads it, and
  otherwise when its measurement runs out of memory. Some runs still hold the model
  whole in this computer's memory: a run under FSDP2 on an unquantized base, where every
  GPU's process but the first holds a whole copy of the model there while it loads (and the
  first one too where it converts the precision, as a full finetune does); under
  `quantization: nf4` only checkpoints (`training.select_best`, `training.save_steps`)
  and `--fsdp-offload` hold the 4-bit model there; and a run with `training.chat_template`
  whose model spills past the GPUs (resized in this computer's memory before it is
  placed); each is refused before the download where those copies (each the base model's
  weights) exceed that memory, a floor: `--fsdp-offload`'s shards, a checkpoint's gather and
  a full finetune's offloaded gradients and optimizer state come on top, uncounted,
  naming the load and its remedy.
  Train a smaller model, run on more or larger GPUs, or on a computer with more memory.
- **A gated or private model:** request access on the model's Hugging Face page, then
  `hf auth login`.
- **A model or a Hub dataset that cannot be fetched** (the run's first step fetches the
  model and the teacher; the data step fetches a Hub dataset): one sentence naming the
  repository or the dataset, with the next step for what failed. A gated one: request
  access on its Hub page, then `hf auth login`. A private one or a wrong name: check the
  name, or request access and `hf auth login`. Offline (`HF_HUB_OFFLINE`, or
  `TRANSFORMERS_OFFLINE` set alone) without it downloaded: connect, unset that
  variable, and run again. No network: check the connection, or `HF_HUB_OFFLINE=1` when
  it is already downloaded. A full disk: as below. Anything else: the library's own
  message, then to check the name, the network and the free disk.
- **A Hub repository with no transformers weights given as the model** (GGUF files
  only, say): refused before the download where it holds no `config.json`, else at the
  download step, before anything loads; name the original model's repository (a GGUF
  repository's page usually names it).
- **A Hub split the dataset lacks:** refused before anything downloads, naming the
  splits it has and the form (`owner/name/config/split`).
- **No network** for anything else the run fetches: check the connection, or
  `HF_HUB_OFFLINE=1` when it is already downloaded.
- **Disk full:** free space, or move what fills it to a larger disk (downloaded models
  live under `HF_HOME`; each run writes its trained model into its own `--out`).
- **Training diverged** (the trained weights hold NaN or inf): nothing is exported; run
  it again with a lower learning rate (`--learning-rate`). The run directory stays.
- **Conversations on a base model** (no chat template): choose an instruct (chat)
  model, or give the rows as prompt and completion or as plain text.
- **A chat template that brings tokens the model does not have, under LoRA:** name the
  model's input and output embedding layers in `lora_args.modules_to_save`, train with
  `--full-finetuning`, or use the instruct (chat) version of the model
  ([a chat template from another model](#a-chat-template-from-another-model)).
- **LoRA on an embedding layer whose weight the other one shares** (`lora.targets` or
  `lora_args.target_parameters` naming one on a tied model with neither trained whole, with or
  without a chat template): merging the adapter would change both layers. Leave both out, or
  train both whole with `lora_args.modules_to_save` (under FSDP2 or beside vLLM,
  `--full-finetuning` instead).
- **A tied model's embedding layers trained apart, under FSDP2 or beside vLLM:** use an untied
  model or `--full-finetuning`, or train on one GPU (FSDP2) and switch vLLM off
  (`--no-use-vllm`), whichever applies.
- **LoRA on the output layer** (`lm_head` in `lora.targets`), on the `actuator` and `trl`
  engines, under a loss that reads that layer itself: SFT's default loss, SFT's Liger loss on
  the `trl` engine, and DPO and GRPO with `training.use_liger_kernel`. Leave it out of
  `lora.targets`; or, on a model whose two layers do not share one weight, use a loss that
  calls it: Liger off (`--no-use-liger-kernel`), and for SFT also
  `trainer_args: {loss_type: nll}`.
- **No C compiler on an NVIDIA machine** (`CC`, else `gcc`, else `clang`, as Triton looks for
  one): install one (`sudo apt install gcc` on Debian and Ubuntu, `sudo dnf install gcc` on
  Fedora) and run it again.
- **An engine or lever that cannot run here** (`unsloth`, `mlx`, vLLM, Liger,
  padding-free batching, a 4-bit base): the reason and the install command, or the
  toggle that switches it off, or for an engine the one to train with instead.
- **Unknown recipe key or column:** the key or columns named; fix the recipe, or map the
  columns with `--columns`.
- **A run directory already used:** pass a new `--out` (or `--new-run-id`); never edit
  evidence to reuse one. (`train` removes what it wrote when it refuses before
  training, so its own refusals leave none, but for a vLLM server that stopped before it
  was ready without `-v`, whose output stays in `RUN/training.log`.)
- **A controller refused `active`:** keep it at `shadow` or `guard`; it lacks a qualified
  sensor, an identified plant, or leverage on this pair.

## Known limits

- A snap browser (Ubuntu's default Firefox) cannot open `actuator ui`'s file, which
  sits in a hidden folder (`~/.local/share`): paste the address `actuator serve`
  printed instead.
- An `lm-eval` task whose per-question score is not right or wrong (`truthfulqa_mc2`'s
  probability) is refused only after the original model is measured.
- An `lm-eval` task defined in Python code (squadv2, squad_completion, swde, fda, the
  scrolls tasks) is refused before anything is spent: its measures are not listed in
  its configuration, so the gate cannot check them first.
- A recipe's separate `tokenizer:` repository is not fetched by the run's first step,
  the download; it is fetched later, when the model loads.
- A MIG slice of a GPU counts as a GPU of unknown memory, so `train` picks the smallest
  listed model there (`--model` names another).
- A numeric `CUDA_VISIBLE_DEVICES` entry is read as nvidia-smi's card at that index,
  while CUDA counts its cards fastest first; on a machine with unlike cards the two can
  name different cards, so give the cards' `GPU-...` UUIDs there, which both read alike.
- vLLM on ARM (aarch64) Linux needs glibc 2.34 or newer: its `tilelang` dependency
  publishes its only ARM wheel for that.
- `actuator search` decides its verdict with its own interval rule (the 95% interval on
  the unseen items excludes 0), not the gate's exact test.
