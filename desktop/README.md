# Actuator Desktop App (Tauri 2)

Lightweight native desktop shell wrapping Actuator Studio (`actuator/ui/static/`) and managing the local FastAPI + SSE backend (`actuator serve`) across **macOS**, **Windows**, and **Linux**.

## What the Desktop Shell Adds

- **One window, one server:** Opening Actuator a second time brings back the window it already has. The app starts its own local server on a free loopback port with a fresh key, and after a crash the next launch comes back to that server and any run it is training, also when the projects folder was changed meanwhile.
- **Nothing to install first:** On first launch the app sets up its own Python environment, downloading a pinned, checksum-checked `uv` when the computer has none. Each step and its output show as it runs; a failed step says why (no internet, the version not published, a full disk, or the installer's last line) and offers Try Again and Copy Diagnostics. A new version of the app updates that environment in place and keeps its add-ons.
- **Closing and quitting:** On macOS, closing the window leaves training running and the Dock icon brings the window back. On Windows and Linux, closing during a run asks whether to keep it running or stop and quit; Keep Running hides the window to the notification area on Windows and minimizes it on Linux (where a desktop may show no tray icon even with the indicator library installed). Quitting during a run asks first, with Keep Running as the default; Stop and Quit stops the server and its runs, also a run it took over from a server that had stopped, and says so if one cannot be stopped.
- **Tray:** An item in the notification area (Windows), the tray (Linux, on desktops that show tray icons) or the menu bar (macOS) says whether a run is training, with Show Actuator and Quit Actuator.
- **The desktop's own ways:** Native menus, including Project and Run; the training run's progress on the Dock or taskbar icon; a notification when a run ends while the window is in the background; Show in Finder or File Explorer; and on macOS, a data file dropped on the Dock icon starts a project from it, without Actuator becoming the default app for that kind of file.
- **Sleep inhibition:** Keeps the computer from idle sleep while a job is queued or running, until it ends, also after the app has quit or crashed: a small helper process (the app started with `--keep-awake`) holds it and ends itself when the server says nothing is running.
- **Remote GPU attach:** Connect the desktop app directly to a remote workstation running `actuator serve --host 0.0.0.0 --allow-remote` from **This Computer** › **Train on Another Computer**.

## Prerequisites

- **Rust toolchain** (`rustup` / `cargo` 1.94+)
- **Node.js 20+** and `npm`
- **Platform SDKs:**
  - **macOS:** Xcode Command Line Tools (`xcode-select --install`)
  - **Windows:** Visual Studio Build Tools (C++ workload) + WebView2 Runtime (pre-installed on Windows 11)
  - **Linux (Debian/Ubuntu):** `libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf` (`libappindicator3-dev` is for the tray: the build finds it with `pkg-config`, the `.deb` depends on `libappindicator3-1` and the AppImage carries it)

## Development

```bash
# 1. Build the React + TypeScript + Vite web studio bundle into actuator/ui/static/
cd actuator/ui/web
npm install && npm run build

# 2. Launch the Tauri desktop app in development mode
cd ../../desktop
npm install
npm run dev
```

### A build between releases

The app keeps its Python environment while the version installed there is the app's own, so a build made between releases, which carries the same version as the one before it, would run the server a previous build installed. After installing such a build, quit Actuator (Stop and Quit, if a run is going), then reinstall the Python side from the checkout the app was built from into the app's environment, which keeps the Training Engine and other add-ons:

```bash
# From the checkout's root; the environment's Python is
#   macOS:   ~/Library/Application Support/ai.iluvatarlabs.actuator/env/bin/python
#   Linux:   ~/.local/share/ai.iluvatarlabs.actuator/env/bin/python
#   Windows: %APPDATA%\ai.iluvatarlabs.actuator\env\Scripts\python.exe
uv pip install --python "$HOME/Library/Application Support/ai.iluvatarlabs.actuator/env/bin/python" \
  --reinstall-package actuator-train --reinstall-package actuator-studio ".[documents]" ./studio
```

## Production Installers

The build scripts keep the building machine's folder and account names out of the app. The release workflow builds nothing unless `desktop/src-tauri/tauri.conf.json`, `desktop/src-tauri/Cargo.toml` (and its lock), `desktop/package.json` (and its lock), `pyproject.toml`, `studio/pyproject.toml` (and their cross-package version pins) name one version and a pushed tag is `v` + that version, since the app installs `actuator-train[app,documents]==<version>` (and `actuator-studio==<version>`) from PyPI:

```bash
python3 desktop/scripts/check_versions.py --tag v0.4.0
```

### macOS (`arm64` `.dmg`)

```bash
cd desktop
npm run build:macos
# Output: desktop/src-tauri/target/aarch64-apple-darwin/release/bundle/dmg/
```

#### Opening an unsigned macOS build (Gatekeeper)

Because public `.dmg` builds are not signed with an Apple Developer ID certificate, macOS Gatekeeper blocks the first double-click with a message saying Actuator cannot be opened or verified. After dragging **Actuator.app** to **Applications**:

1. Try to open **Actuator** once (or Control-click **Actuator.app** and choose **Open**).
2. Open **System Settings › Privacy & Security**, scroll to the **Security** section, and click **Open Anyway** next to the notice for Actuator.
3. Confirm **Open** (or from Terminal, clear the download quarantine flag with `xattr -dr com.apple.quarantine /Applications/Actuator.app`).

This is only needed once per newly downloaded release.

### Windows (NSIS `.exe`)

```bash
cd desktop
npm run build:windows
# Output: desktop/src-tauri/target/release/bundle/nsis/
```

### Linux (AppImage + `.deb`)

```bash
cd desktop
npm run build:linux
# Outputs:
#   desktop/src-tauri/target/release/bundle/appimage/
#   desktop/src-tauri/target/release/bundle/deb/
```

## License

The desktop app is licensed under AGPL-3.0-only ([COPYING](../COPYING)), as is Actuator Studio (`actuator-studio`), the web interface and local server it runs. The app installs both `actuator-train` (Apache-2.0) and `actuator-studio` (AGPL-3.0-only): see [NOTICE](../NOTICE) at the top of the repository. Third-party Rust crates and bundled web interface libraries included in the desktop installers are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md), which is also packaged inside each installer.
