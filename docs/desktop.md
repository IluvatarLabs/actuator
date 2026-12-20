# Desktop App & Web UI

Train a model on your own files without opening a terminal, find out whether it got better, chat with it and export it. Train on this computer, or on another computer you connect to.

---

## 1. Install the Desktop App

Download the installer for your computer from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest):

- **macOS (Apple silicon):** `.dmg`
- **Windows:** `.exe`
- **Linux:** `.deb` or `.AppImage`

### First launch

The first launch needs the internet. Actuator sets up its own copy of Python and installs `actuator-train` and `actuator-studio` into its own folder; it does not use or change a Python already on your computer, and nothing has to be installed first. A strip at the top of the window shows each step and what it prints.

If a step fails, the strip says what went wrong in one sentence, with **Try Again** and **Copy Diagnostics**: no internet connection, this version of Actuator not published yet (or its download refused), not enough free disk space, or otherwise the installer's own last line.

Opening Actuator a second time brings back the window it already has.

### Install the Training Engine (once per computer)

On a new computer, **New Training Run** says *This computer needs the Training Engine to train*, and names the computer it is for and how much it downloads. The Training Engine holds what this computer needs to train, judge, chat and export.

1. Choose **Install the Training Engine**.
2. Choose **Install**. The install shows what it is doing as it runs; **Show Log** shows everything it prints. You can close it and the install goes on.
3. When it is done, choose **Continue**. Setup moves on by itself.

If the install fails, choose **Try Again**. You can also install it from **Library › Add-ons**. To train on another computer instead, choose **Train on Another Computer…** (see section 5).

---

## 2. Train Your First Model

1. Choose **New Training Run** in the sidebar (⌘N on a Mac, Ctrl+N on Windows and Linux).
2. Choose **Try the Sample**: a built-in set of 128 short questions and answers, enough to hold some back for a verdict.
3. Leave everything else as it is. **Run Preview** shows what will run: the engine, its planned length, how many examples it holds back, and the memory it needs here.
4. Choose **Start Training** (⌘↵ on a Mac, Ctrl+Enter on Windows and Linux).

The **Training** stage shows progress, each phase and the loss as it is logged (**Smooth** and **Heavy** even out a noisy loss curve). A run that learns by trying also shows **Latest Answers It Tried** and what each scored, and a run that trains an external agent program shows the loopback address (`Your agent talks to:`) with a **Copy** button. **Stop and Keep** stops training and keeps what it has learned so far; that is judged as a finished run is, and the run says the step it stopped at. **Cancel Training** stops it now and no model is made from it. Any progress it saved stays in its folder, so **Resume** can carry on from it. From the menus or the keyboard, both act on the run on screen; on any other run they name it and ask first.

### Your own examples

Drop a file anywhere on the window, or use the **Choose…** menu on Setup:

- **Choose File…**: JSONL, JSON, CSV, Parquet or text.
- **Type Examples**: a question and the answer the model should give, one pair at a time.
- **Paste a File's Text**: JSON Lines, CSV or plain text.
- **From Hugging Face…**: a dataset by its name (you can also enter a Verifiers `vf:` or Harbor `harbor:` environment spec here, or start from a catalog recipe file).
- **From an Environment…**: choose one of the built-in environments, or pick **Your own environment server** (`openenv:`) and paste a Hugging Face Space URL, a local server address (`http://127.0.0.1:8000`), or a Docker image (`docker://image`). Click **Check Environment** before training to test the checker against reference, empty, and cheating answers — it reports **Passed**, **Partly checked**, **Can be gamed**, or **Broken** in plain words.
- **Write Examples from Documents…**: PDF, Word, Markdown or text. A model on this computer (from Ollama, or one already downloaded) writes questions and answers from them.
- **Agent Tasks…**: tasks for an agent, such as Pi or OpenCode, to work through (see below).

Each training run belongs to a project, named after its examples. The sidebar lists your projects; open one to see its runs and its examples.

### What It Learns & Pre-Run Compatibility Checks

Under **What It Learns**, leave **Chosen from your examples (default)** for automatic method detection, or choose a goal directly — including **Learning from hints in your examples** (`--goal self-distill`, single-GPU on-policy self-distillation from a hint or reference answer in each row).

As you adjust settings, **Run Preview** runs Actuator's pre-load compatibility checks before anything downloads:

- Automatic adjustments Actuator makes for you (such as keeping expert routing fixed on an MoE model or turning off fused LoRA for merge-aware training) appear as plain-English plan notes.
- Choices that can degrade training appear as warning cards with one-click fix buttons.
- Conflicting combinations (such as 4-bit weights with merge-aware training, or a veto rubric without an exact checker) mark the run **Won't start** and offer one-click fix buttons that update the conflicting setting in place.

### Agent tasks

To make an agent better at its tasks, choose the **Agent Tasks** tab beside **Examples & Files** on Setup.

> **Linux + Docker 28+ required for agent-task containers:** In this release, agent-task container runs (task screening, rollouts, harness refinement, co-optimization, and harness evaluation) run only on **Linux with Docker Engine 28.0 or newer**. On macOS and Windows, Setup and **Judge on Another Test** show a plain notice and keep **Start** disabled; regular **Examples & Files** training and Mac MLX are unchanged, and you can connect the Desktop App on macOS or Windows to a Linux host via **Train on Another Computer** (section 5).

- **Start from a recipe** lists the five ready-made recipes and whether each runs on this computer; **Use** fills in the form, and **Open Recipe…** opens one the form cannot hold as it is.
- **Tasks**: a Harbor task set by its name, or **Choose Folder…** for your own.
- **Agent harness**: Pi, OpenCode, Hermes or Codex (all four offered with pinned releases).
- **What to improve**: **The Model** (train an adapter while the agent works through tasks; needs an NVIDIA card), **The Harness** (rewrite the agent's instructions with **Rewrite Instructions**, or give it skills with **Teach Skills**, while the model stays as it is), or **Both**, in turns (which also trains the model alone on the same number of tries so the Verdict can say whether improving both beat training the model alone). On a Linux computer without an NVIDIA card, Setup starts on **The Harness**.
- **Reflection model**: the model that proposes changes to the harness, with its server's address if it is not the usual one.

**Before This Can Run Here** lists anything still missing, each with its fix: an add-on (**Install All Agent Add-ons…** installs the **Agent Harness Suite (All-in-One)**), Docker installed and running (**Check Again**), the reflection model's key, or a model server. **Start Training** waits until the list is empty. Each task runs in Docker on an isolated offline network with no internet or host access (reaching only the model through Actuator's relay).

The Verdict shows the agent's success rate on held-back tasks before and after, its cost per task, a behavior check, and for **Both** what each change did on its own and against equal-budget model training. **Export** offers the trained adapter, the harness changes (**Copy Changes**), or both together. The [Agent Harnesses guide](harness.md) explains every part.

### More settings

Setup's **Basic** view shows the few settings most runs need, **Advanced** shows more — including **Protect what it knew** (`--agem`, automatically disabled when the Mac MLX engine is explicitly selected), plus **FP8 Training** (`tensorwise` / `rowwise`), **Quantization-Aware Training**, and **QAT Warmup Steps** on NVIDIA CUDA — and **All** opens the Inspector with every setting `actuator train` has. **Run Preview** surfaces live compatibility notes and one-click fixes before a run starts (for example, pairing **Protect what it knew** with a KL anchor or turning it off).

In **Settings › For Experts**:
- **Show Every Setting** adds each setting's command-line flag, the command under each button that starts something, and detailed comparison metrics (KLD, perplexity delta, and tool timing) beside finished GGUF exports.
- **Allow Refusal Removal (Abliteration)** is locked off by default in Studio and must be explicitly enabled there (with confirmation) before refusal removal or its add-on can be used in the app (explicit CLI `actuator abliterate` remains available directly to CLI users).
- **Allow Vocabulary Trimming** is locked off by default in Studio and enforced by the server across every job kind (exports, recipes, pipelines, search, training, and resume) because trimming drops unused words so the model can no longer output removed words on unrelated topics; enabling it (with confirmation) takes effect immediately without restarting the server.
- **Allow AI Coding Assistants on This Computer (MCP)** is also off by default there (see section 6).

---

## 3. Read the Verdict

When a run ends, the **Verdict** stage says whether your model is better than the model it started from, on examples held back from training: how many came out better, the same and worse. Both models also answer a few of those questions, and each answer is checked for being blank, repeating itself, being unreadable, leaking unparsed tool-call tags, or not stopping. If your model's answers fail that check, the headline says which and on how many, and the result is not counted as better. Where no answers were checked (examples with no questions), the Verdict says the result rests on fit alone.

- **Held-Back Examples** lists them, one row each, with both answers for the first few. Open a row to read the expected answer and the two replies side by side; **Raw** shows the exact text. Filter them by Better, Same or Worse.
- **Ask Both in Chat** asks the original and your model the same question.
- **The numbers behind it** shows the average change, which direction is better, how likely the result is to be chance, **Bits per byte (lower is better)** (tokenizer-invariant compression on the held-back text), the **Shortcut check** result (if an integrity audit ran; any detected shortcut or cheating also appears as a warning banner at the top of the Verdict), and a **By group** table whenever examples carry subgroup labels (`eval_name`).
- **Re-score with Another Checker…** (shown at the bottom of the Verdict on reward-scored runs): scores the held-back answers this run already saved using a different verifier (`env:math-verify`, `judge:<model>`, or `file.py:function`) with no model loaded and no GPU needed, reporting overall and per-group results immediately.

A verdict needs examples held back from training. Once you have 30 or more different examples, Actuator holds back a tenth of them on its own (at least 5, at most 200); with fewer, the run trains without a verdict, and Setup says so before you start.

If a run's record no longer matches the files it was worked out from, the Verdict says *Record does not verify* and shows none of its figures.

If a run was refused or failed, the Verdict says why and, where there is one, offers the change that fixes it.

### Compare and train again

- **Train Again** starts a new run from this run's examples and settings.
- **Compare Runs** (⌘D on a Mac, Ctrl+D on Windows and Linux) shows the settings that differ, how training went, and the examples that came out differently.
- A project's **New Run** menu also offers **Search**, **Judge on Another Test**, **Merge Models**, **Build a Pipeline** (with the 89-recipe catalog organized into 10 grouped categories, visual Lego block editing for multi-step `steps:` recipes, and YAML editing for linear `stages:` and single-stage recipes), and (once unlocked in **Settings › For Experts**) **Remove Refusals**. Where one needs an add-on, Actuator offers to install it.

---

## 4. Chat and Export

### Chat

The **Chat** stage talks to the model a run kept. Turn on **Compare with Original** to see the model you started from answer beside it. **Copy** sits under each reply and **Regenerate** under the last; **New Chat** starts over. You can give the model instructions, and a picture where the model reads pictures. Each run keeps its chat while the app is open.

Chat needs the Training Engine.

### Export

The **Export** stage lists the ways out this computer can make for this run, with their sizes where they can be worked out:

- **Make a Smaller Copy**: shrinks this run's model for where it will run (a GGUF file sized to a memory budget, an Apple Silicon MLX model, or a vLLM checkpoint) as a multi-stage run of its own — automatically merging a LoRA adapter first, shrinking the weights, and checking how close the smaller copy stays to this model on the run's held-back examples.
- **Add to Ollama**: needs [Ollama](https://ollama.com) installed. Choose the name it gets there (if Ollama already has a model with that name, you are asked before it is replaced); the `ollama run` line to copy is shown under it.
- **Save the File**: a model file, small or full.
- **More Formats**: every other format this computer can export.
- **Push to Hugging Face**: sign in first in **Settings**.

**Smaller Copies of This Run** lists every smaller copy made from this run (including resumed runs) with its verdict summary, size, and **Show in Finder** (on Windows and Linux, the file manager) where the files are on this computer, or their path with **Copy**. **Exports of This Run** lists direct exports (and any GGUF written directly by a recipe) the same way — showing a per-export **quality line** under each finished GGUF with how often it picks the same next token as the full-size model, its estimated memory fit, compact long-context recall and paired agent-loop summary lines whenever those checks were run, and (when **Show Every Setting** is on) its KLD, perplexity change, and local tool timing. Vocabulary-trimmed exports display a clear amber warning that removed words cannot be generated on other topics and that agreement is measured on kept words only. The project's page lists exports too.

**Download** saves a finished export to the computer you are using. It is offered in a browser (`actuator ui`, Colab, or a server reached over SSH) and in the app when it is connected to another computer (section 5), where the files are not on your own disk. A single GGUF file downloads as that file; every other export (a LoRA adapter, a merged model, MLX, several GGUF types at once) downloads as one `.zip` of its folder. In the app connected to another computer, the download opens in your web browser, which shows where it went. If the files cannot be sent (they were removed on that computer, for example), the app says why instead. A download that stopped part way starts again from **Download**.

### Shrink a Model

Open **Shrink a Model** in the sidebar (or from a project's **New Run** menu) to compress **any** model — a run you trained here, a local folder, or a Hugging Face model — or to check a quantized copy you already have:

- **Make a Smaller Copy:** Pick your model and optional calibration (**Tune it on**) and evaluation (**Check it on**) files, then choose **Use a Recipe** (ready-made compression recipes, with **Change These Steps** to customize any stage) or **Choose the Steps** (add, tune, remove, or reorder steps such as weight rotation, MoE pruning, shrinking for GGUF / MLX / vLLM, **Recover Quality (EoRA)**, **Speed Up Generation (Draft Head)**, and checking against the full model). A live compatibility panel validates your steps against this computer and the chosen model before anything downloads; when **Settings › For Experts → Show Every Setting** is on, **Recipe File and Command** shows the exact YAML and `actuator run` command.
- **Check One You Have:** Select a smaller copy made here (or enter any `.gguf` file, folder, or Hugging Face model) and its full 16-bit model to run a Quantized Verdict showing next-token agreement, first-32-token reply match, divergence (`±` standard error), reply sanity check, size, speed, and (when enabled) long-context recall and paired agent-loop scores.
- **Multi-stage progress, Resume & add-ons:** Pipelines show each stage's progress as it runs; if a multi-stage shrink stops or is cancelled, **Resume** picks up from the last completed stage without repeating earlier work. Making a vLLM copy or running EoRA recovery uses the **vLLM Quantization** add-on, checking a vLLM copy uses the **vLLM** add-on (Linux with an NVIDIA GPU), and training a speculative EAGLE-3/MTP draft head uses the isolated Linux CUDA **Speculative Draft Head (SpecForge)** add-on — Studio detects missing add-ons and offers to install them before a job starts.

---

## 5. Train on Another Computer

Run the app on your laptop while a computer with a GPU (at home, at work or in the cloud) does the training.

### On the GPU computer

```bash
pip install actuator-studio
actuator serve
```

It prints an address to paste into a browser. The part after `token=` is the server's key: keep it to yourself.

### Connect to it

Forward its port to your laptop over SSH:

```bash
ssh -L 8765:127.0.0.1:8765 you@your-gpu-server
```

Then either:

- In the app, open **Library › This Computer**, and under **Train on Another Computer** enter the address `http://127.0.0.1:8765` and the key, then choose **Connect**. **Use This Computer** switches back. If that computer has no Training Engine yet, the app offers to install it there.
- Or paste the address `actuator serve` printed into your laptop's browser.

Models you export there stay on that computer; **Download**, beside each finished export, brings a copy to your laptop (section 4).

---

## 6. Settings, Storage, and AI Coding Assistants (MCP)

Open **Settings** in the sidebar's Library (⌘, on a Mac, Ctrl+, on Windows and Linux).

- **Hugging Face:** sign in with an access token, for models that need access and for pushing.
- **Offline:** nothing is downloaded; only models and examples already on this computer are used.
- **Storage:** where downloaded models are kept, and where projects and runs are kept. **Choose…** picks another folder; a folder for projects must be empty or one Actuator kept projects in before. Nothing is moved: a folder you leave keeps what it holds. A new folder is used once Actuator's server restarts; **Restart Now** does that when no run is going.
- **For Experts:**
  - **Show Every Setting:** adds each setting's command-line flag and the command under each action button.
  - **Allow Refusal Removal (Abliteration):** locked by default; requires explicit confirmation before unlocking refusal removal or its add-on.
  - **Allow Vocabulary Trimming:** locked by default and enforced server-side across all job kinds; requires explicit confirmation before unlocking GGUF vocabulary trimming.
  - **Allow AI Coding Assistants on This Computer (MCP):** off by default; takes effect immediately (or for a single server run via `actuator serve --mcp`). Once enabled, Settings shows ready-to-copy `claude mcp add` and `codex mcp add` commands that run the restart-proof `actuator mcp` stdio bridge — no port or bearer token is stored in your assistant's config, and the bridge automatically finds the running Actuator server again after restarts.
    - **What an AI assistant can do:** inspect hardware/models/recipes/options, validate recipes and preview runs, check an RL environment (`POST /v0/env/check`), start/stop/cancel jobs, read logs/metrics/verdicts/receipts, re-score a run's saved answers, and install the Training Engine.
    - **What an AI assistant cannot do:** it cannot change any Setting (including unlocking Refusal Removal), sign in or out of Hugging Face, delete runs/files/downloaded models, rename projects, or open Chat — every request outside the explicit route allowlist is refused.
- **About:** the versions of Actuator and the app, plus **Check for Updates**.

If a run is still training in the folder Actuator used before (you chose a new folder while it ran, or a drive that was missing came back), Actuator opens on that run first, and uses the new folder once its server restarts.

By default, projects and runs are kept in the `Actuator` folder in your home folder, and downloaded models in Hugging Face's own folder (`.cache/huggingface/hub` in your home folder). **Settings › Storage** shows where they are now.

The app keeps its own Python and its logs in its data folder:

- **macOS:** `~/Library/Application Support/ai.iluvatarlabs.actuator`
- **Windows:** `%APPDATA%\ai.iluvatarlabs.actuator`
- **Linux:** `~/.local/share/ai.iluvatarlabs.actuator`

The tool that installs Actuator and its add-ons, uv, also keeps a cache of what it downloads; on macOS and Linux it is `.cache/uv` in your home folder by default.

### Updating

Install the new version over the old one. The first time it opens, it updates its own copy of Actuator, which needs the internet once, and keeps your add-ons, projects and settings. Opened without a connection, it says the update needs one; where the copy it already has works with the new version's screens, it opens with that copy instead and says the update is waiting.

If a run started by the older version is still training when the new one opens, Actuator asks whether to wait for it to finish (the new version opens when it does) or to stop it and update now. A run stopped there makes no model; any progress it saved stays in its folder, so **Resume** can carry on from it.

---

## 7. Closing and Quitting

Closing the window never stops a run.

- **macOS:** closing the window hides it; runs keep going. Click Actuator in the Dock, or **Show Actuator** in its menu-bar item, to bring it back.
- **Windows and Linux:** closing the window quits when nothing is running. During a run, or when Actuator cannot tell whether one is, it asks: **Keep Running**, or **Stop and Quit**, which stops the runs and quits.
    - **Windows:** Keep Running hides the window to the notification area. A click on Actuator's icon there, **Show Actuator** in its menu, or opening Actuator again brings it back. If the icon could not be made, Keep Running minimizes the window instead. Dismissing the question leaves the window as it is.
    - **Linux:** Keep Running minimizes the window. Bring it back as you would any minimized window, or open Actuator again; where your desktop shows tray icons, **Show Actuator** in Actuator's tray item does it too. Dismissing the question counts as Keep Running.

Actuator's item in the notification area on Windows, the menu bar on a Mac, or the tray on a Linux desktop that shows tray icons, says whether a run is training, with **Show Actuator** and **Quit Actuator**.

Quitting during a run (⌘Q on a Mac, Ctrl+Q or **File › Quit Actuator** on Windows and Linux, or **Quit Actuator** in the tray or menu-bar item) asks first. **Stop and Quit** stops the runs now and no model is made from them, as **Cancel Training** does; any progress they saved stays in their folders, so **Resume** can carry on from it. Actuator quits once they have stopped; **Keep Running**, or dismissing the question, leaves them training and Actuator open. If Actuator cannot stop its server or a run, it says so and stays open.

On a Mac, Quit from the Dock's menu cannot ask first: a run keeps training, and Actuator comes back to it the next time you open it. The same happens if Actuator crashes or is force quit.

While a run is going, Actuator keeps the computer from going to sleep on its own, until the run ends, also when Actuator was quit from the Dock or stopped unexpectedly. It shows the run's progress on its Dock or taskbar icon. When a run ends while you are in another window, you get a notification; Actuator asks for permission when your first run starts.

---

## 8. When Something Goes Wrong

- **The first launch or an update stopped.** The strip says why. Fix that (connect to the internet, or free some disk space), then choose **Try Again**.
- **The app could not start its server.** Choose **Try Again**. **Copy Diagnostics** copies the install and server logs, with every key removed, to paste into an [issue](https://github.com/IluvatarLabs/actuator/issues).
- **The server is not answering.** The app keeps trying; runs already started go on.
- **Actuator could not stop its server or a run.** It says which process it could not stop; restarting the computer stops it.
- **A run was refused or failed.** The Verdict says why and, where there is one, offers the change that fixes it.
- **A run failed partway, for example out of memory.** The run's screen says why (such as "not enough memory") and, where the run saved its progress, the step it was kept up to; **Resume** carries on from there. Resume keeps the run's settings, so after running out of memory it helps once memory something else was using is free; if it runs out again, choose **Train Again** with **Low memory** on or a smaller model. If the newest saved progress was not written whole (the computer crashed or lost power during a save), Resume uses the save before it, and the resumed run's console names the damaged file.
- **Something needs an add-on.** Actuator names the add-on and offers to install it.

---

## 9. Use It in a Browser (`actuator ui`)

To use your browser instead of the app, install Actuator Studio (`actuator-studio`, AGPL-3.0-only; or `actuator-train[app]`) with Python and start it:

```bash
pip install actuator-studio
actuator ui
```

Actuator starts its server and opens the same screens in your browser, where you install the Training Engine the same way. The server listens only on this computer and asks for its key on every request; the address it prints holds the key. To use new storage folders from a browser, stop the server (Ctrl-C) and start it again.
