# Actuator

**Fine-tune a language model on your own data, on your own machine, and find out
whether it actually got better.**

> *“The first principle is that you must not fool yourself—and you are the easiest
> person to fool.”*
>
> — Richard Feynman, *Cargo Cult Science*

Use it as a browser app, from the command line, or from your own code. Actuator picks
the model, the method and the settings for your hardware, trains, scores the result
against the model you started from, and hands you something you can chat with, run in
Ollama, or share.

| The world's fastest | The world's best models | The world's easiest |
| --- | --- | --- |
| On NVIDIA GPUs Actuator trains with its own engine, on Apple Silicon with MLX, and uses vLLM for reinforcement learning, with every speed and memory setting chosen for you; you can also [choose Unsloth's engine](docs/usage.md#install). | Every run is scored against the original model on examples it never trained on, and a model that measurably got worse is held back, never exported unless you say so. | No code, no config files and no hyperparameters to pick: give it your examples and it does the rest, in a browser app or with one command. |

## Quick start

### 1. Install

```bash
git clone https://github.com/IluvatarLabs/actuator.git
cd actuator
sh scripts/install.sh --source .
source actuator-env/bin/activate
```

The installer looks at your machine and installs what fits it into one folder,
`actuator-env`; delete the folder to uninstall. To update, run `git pull`, delete the
folder and run the installer again ([update an install](docs/usage.md#update-an-install)).
The last line makes the `actuator`
command available in this terminal (run it again in a new one). Then work whichever
way suits you: the app, the command line, or your own code.

### 2. Open the app

```bash
actuator ui
```

Actuator opens in your browser and runs only on your machine. Add your examples (paste
them, choose a file, or name a Hugging Face dataset), let Actuator choose a model, and
start training. You watch it learn, see whether it got better, chat with it, and export
it to Ollama with one button.

If the browser does not open by itself, paste the address `actuator ui` prints. On a
remote machine, connect with the port forwarded first
(`ssh -L 8765:127.0.0.1:8765 you@machine`), then paste that address into your own
browser: [the web app](docs/usage.md#the-web-app).

### 3. Or use the command line

Each step the app walks you through is one command here, so it runs over SSH and in
scripts.

```bash
# Train. This prints the folder it wrote, called RUN below.
actuator train my-data.jsonl

# Is it better than the model you started from?
actuator explain RUN --plain

# Talk to it.
actuator chat RUN/export-native

# Run it in Ollama (install Ollama first: https://ollama.com/download).
actuator export RUN/export-native --gguf --ollama my-model --out my-model-gguf
ollama run my-model

# Share it on Hugging Face, private unless you add --public (log in once first).
hf auth login
actuator push RUN/export-native --repo you/my-model
```

`my-data.jsonl` holds one example per line, in the shape you already have:

```json
{"prompt": "What is your refund window?", "completion": "30 days from delivery."}
```

Chats (`messages`), pairs of a better and a worse answer (`chosen` and `rejected`) and
answers labelled good or bad work the same way, and so do CSV, JSON, Parquet and
plain-text files and Hugging Face datasets:
[your data](docs/usage.md#train-in-one-command). Actuator picks a base model that fits
your machine and downloads it from Hugging Face; `--model owner/name` names your own.

No data yet? Train a toy model on a sample Actuator ships. It is a 20 MB download that
checks your install; the result says nothing about quality.

```bash
actuator train --data example:tiny-sft \
  --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd \
  --fast --out first-run
```

### 4. Or call it from your own code

- **From any language.** The app is a page over a local HTTP API, and your own program
  can call the same API: start a training job, follow its progress, read the verdict,
  chat with the result. `actuator serve` starts it. The routes are in the
  [API contract](docs/api/job-api-v0.yaml), and [the web app](docs/usage.md#the-web-app)
  says where a program finds its key.
- **From Python.** If you build your own TRL trainer, one `attach()` call adds
  Actuator's guardrails and controller to it: [integration](docs/integration.md). A
  training loop of your own (plain PyTorch, say) can implement the same
  [host contract](docs/integration.md#integrating-another-host). Or keep your own
  trainer and evaluator: Actuator runs them as one workflow, checks that your evaluator
  compared the result with the original model, and applies your pass marks:
  [your own trainer](docs/native-workflows.md).
- **From a script.** Every command reports success or refusal in its
  [exit code](docs/usage.md#exit-codes), and `actuator explain RUN --json` prints the
  result for a program to read.

## The answer you get

One sentence, like this one from a real run:

```text
On the 200 examples you held back, your model did better on 180 and worse on 20; that is a real improvement.
```

Before training, Actuator sets some of your examples aside. Afterwards it scores the
original model and your trained model on those same examples, one by one. If your model
came out measurably worse, it says so and holds it back; the model is kept, and you can
still [export it anyway](docs/usage.md#export-a-model-the-gate-blocked). Everything behind
the sentence is kept in the run folder: [reading the result](docs/usage.md#read-the-result).

## What it can do

- **Train the way your data calls for.** Learn from examples (SFT), from pairs of a
  better and a worse answer (DPO, ORPO), from answers labelled good or bad (KTO), from
  a reward you write ([GRPO](docs/usage.md#grpo-prompts-and-a-reward) reinforcement
  learning, with [tools](docs/usage.md#tools-and-environments),
  [tasks in containers](docs/usage.md#tasks-in-containers) and
  [asynchronous generation](docs/usage.md#asynchronous-grpo)), or from a larger
  teacher model ([distillation](docs/usage.md#distillation-learn-from-a-teacher)).
- **LoRA, QLoRA or every weight.** A LoRA adapter by default; a 4-bit base for any model,
  [mixture-of-experts models](docs/usage.md#qlora-on-a-mixture-of-experts-model) and
  [Unsloth's 4-bit checkpoints](docs/usage.md#start-from-a-4-bit-checkpoint) included; or
  [full fine-tuning](docs/usage.md#full-fine-tuning) with `--full-finetuning`.
- **Use your data as it is.** JSONL, JSON, CSV, Parquet or plain text, or a Hugging
  Face dataset by name. Chat `messages`, ShareGPT, Alpaca and Dolly layouts are
  recognized without any mapping,
  [several datasets](docs/usage.md#several-datasets) can be mixed, and
  [rows with images](docs/usage.md#train-on-images) train a vision model.
- **Use the hardware you have.** One NVIDIA GPU or
  [several](docs/usage.md#two-or-more-gpus) (`--gpus 2`), an Apple Silicon Mac, the CPU,
  or a [Docker container](docs/usage.md#docker). Actuator
  [fits any model to your card](docs/usage.md#fit-a-model-to-your-gpu), and
  `--low-memory` fits a larger model on a smaller card.
- **Chat with it as it was trained.** Its own settings and thinking setting by default,
  a [thinking switch](docs/usage.md#chat-settings-and-thinking), and a picture for a
  vision model.
- **Go quick or go thorough.** `--fast` for a first try, `--balanced` by default,
  `--best` to train longer and keep the best checkpoint.
- **Run the result anywhere.** GGUF for Ollama, LM Studio and llama.cpp; vLLM, MLX and
  torchao formats; or the adapter alone: [quantize](docs/usage.md#quantize).
- **Stop and resume.** Stop early and keep the model (a run on a Mac's MLX engine
  trains to its end). With `--save-steps N`, a killed run resumes from the last
  checkpoint written in full:
  [stop and resume](docs/usage.md#stop-resume-and-checkpoints).
- **Go beyond training.** [Merge models](docs/usage.md#merge-models),
  [remove refusals](docs/usage.md#remove-refusals), train
  [reward models](docs/usage.md#reward-models), and
  [track runs](docs/usage.md#track-a-run) in Weights & Biases, TensorBoard or trackio.
- **Change anything.** Every choice Actuator makes is written to a plain recipe file
  with the reason beside it. Edit any value and run it again:
  [every setting](docs/usage.md#named-recipes-and-every-key).

For researchers, an optional
[closed-loop controller](docs/usage.md#control-optional) can steer training while it runs.

## What you need

- **Linux with an NVIDIA GPU.** The recommended setup, and the one Actuator is tested
  on. Without a GPU it trains on the CPU.
- **An Apple Silicon Mac** (macOS 14 or newer). Experimental: training with its `mlx`
  engine is not yet tested on a Mac.
- **Windows.** Through [WSL2](docs/usage.md#windows-through-wsl2) with an NVIDIA GPU;
  not yet tested.

You need `git`, `curl` and, on Linux, `gcc` (`sudo apt install gcc`); the installer brings
its own Python (3.12, the version Actuator is tested with). On an NVIDIA machine the
install takes about 9 GB of disk, before any model you download.

## Learn more

- [User guide](docs/usage.md): the commands, options and files.
- [Release notes](docs/releases/v0.1.0.md): what is in 0.1.0, benchmarks and known
  limits.
- [Examples](examples/README.md), [bringing your own trainer](docs/native-workflows.md)
  and [attaching the controller to it](docs/integration.md).

Actuator is built on TRL and transformers, mlx-lm, vLLM, llama.cpp, Ollama, mergekit
and heretic.

## License

Actuator is source-available under the PolyForm Noncommercial License 1.0.0, free for
non-commercial use. The terms are in [LICENSE](LICENSE). Data files taken from other people's
datasets are distributed under their own licences instead, listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
