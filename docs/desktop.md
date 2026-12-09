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

The **Training** stage shows progress, each phase and the loss as it is logged (**Smooth** and **Heavy** even out a noisy loss curve). A run that learns by trying also shows the latest answers it tried and what each scored. **Stop and Keep** stops training and keeps what it has learned so far; that is judged as a finished run is, and the run says the step it stopped at. **Cancel Training** stops it now and no model is made from it. Any progress it saved stays in its folder, so **Resume** can carry on from it. From the menus or the keyboard, both act on the run on screen; on any other run they name it and ask first.

### Your own examples

Drop a file anywhere on the window, or use the **Choose…** menu on Setup:

- **Choose File…**: JSONL, JSON, CSV, Parquet or text.
- **Type Examples**: a question and the answer the model should give, one pair at a time.
- **Paste a File's Text**: JSON Lines, CSV or plain text.
- **From Hugging Face…**: a dataset by its name.
- **From a Built-in Environment…**: tasks a checker scores, for learning by trying.
- **Write Examples from Documents…**: PDF, Word, Markdown or text. A model on this computer (from Ollama, or one already downloaded) writes questions and answers from them.

Each training run belongs to a project, named after its examples. The sidebar lists your projects; open one to see its runs and its examples.

### More settings

Setup's **Basic** view shows the few settings most runs need, **Advanced** shows more, and **All** opens the Inspector with every setting `actuator train` has. In **Settings › For Experts**, **Show Every Setting** adds each setting's command-line flag, and the command under each button that starts something; **Allow Refusal Removal (Abliteration)** is locked by default in Studio and must be explicitly enabled there (with confirmation) before refusal removal or its add-on can be used in the app (explicit CLI `actuator abliterate` remains available directly to CLI users).

---

## 3. Read the Verdict

When a run ends, the **Verdict** stage says whether your model is better than the model it started from, on examples held back from training: how many came out better, the same and worse. Both models also answer a few of those questions, and each answer is checked for being blank, repeating itself, being unreadable or not stopping. If your model's answers fail that check, the headline says which and on how many, and the result is not counted as better. Where no answers were checked (examples with no questions), the Verdict says the result rests on fit alone.

- **Held-Back Examples** lists them, one row each, with both answers for the first few. Open a row to read the expected answer and the two replies side by side; **Raw** shows the exact text. Filter them by Better, Same or Worse.
- **Ask Both in Chat** asks the original and your model the same question.
- **The numbers behind it** shows the average change, which direction is better, and how likely the result is to be chance.

A verdict needs examples held back from training. Once you have 30 or more different examples, Actuator holds back a tenth of them on its own (at least 5, at most 200); with fewer, the run trains without a verdict, and Setup says so before you start.

If a run's record no longer matches the files it was worked out from, the Verdict says *Record does not verify* and shows none of its figures.

If a run was refused or failed, the Verdict says why and, where there is one, offers the change that fixes it.

### Compare and train again

- **Train Again** starts a new run from this run's examples and settings.
- **Compare Runs** (⌘D on a Mac, Ctrl+D on Windows and Linux) shows the settings that differ, how training went, and the examples that came out differently.
- A project's **New Run** menu also offers **Search**, **Judge on Another Test**, **Merge Models**, **Run a Recipe File**, and (once unlocked in **Settings › For Experts**) **Remove Refusals**. Where one needs an add-on, Actuator offers to install it.

---

## 4. Chat and Export

### Chat

The **Chat** stage talks to the model a run kept. Turn on **Compare with Original** to see the model you started from answer beside it. **Copy** sits under each reply and **Regenerate** under the last; **New Chat** starts over. You can give the model instructions, and a picture where the model reads pictures. Each run keeps its chat while the app is open.

Chat needs the Training Engine.

### Export

The **Export** stage lists the ways out this computer can make for this run, with their sizes where they can be worked out:

- **Add to Ollama**: needs [Ollama](https://ollama.com) installed. Choose the name it gets there (if Ollama already has a model with that name, you are asked before it is replaced); the `ollama run` line to copy is shown under it.
- **Save the File**: a model file, small or full.
- **More Formats**: every other format this computer can export.
- **Push to Hugging Face**: sign in first in **Settings**.

**Add to Ollama** and **Save the File** need Linux or a Mac today. On Windows they are not offered yet, as Actuator does not fetch the tools that make the file there; make it in WSL with the command line instead (`actuator export`, see the [export guide](export.md)).

**Exports of This Run** lists what you have exported, with **Show in Finder** (on Windows and Linux, the file manager).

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

---

## 6. Settings and Storage

Open **Settings** in the sidebar's Library (⌘, on a Mac, Ctrl+, on Windows and Linux).

- **Hugging Face:** sign in with an access token, for models that need access and for pushing.
- **Offline:** nothing is downloaded; only models and examples already on this computer are used.
- **Storage:** where downloaded models are kept, and where projects and runs are kept. **Choose…** picks another folder; a folder for projects must be empty or one Actuator kept projects in before. Nothing is moved: a folder you leave keeps what it holds. A new folder is used once Actuator's server restarts; **Restart Now** does that when no run is going.
- **About:** the versions of Actuator and the app.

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
- **Something needs an add-on.** Actuator names the add-on and offers to install it.

---

## 9. Use It in a Browser (`actuator ui`)

To use your browser instead of the app, install Actuator Studio (`actuator-studio`, AGPL-3.0-only; or `actuator-train[app]`) with Python and start it:

```bash
pip install actuator-studio
actuator ui
```

Actuator starts its server and opens the same screens in your browser, where you install the Training Engine the same way. The server listens only on this computer and asks for its key on every request; the address it prints holds the key. To use new storage folders from a browser, stop the server (Ctrl-C) and start it again.
