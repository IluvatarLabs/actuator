# Actuator Desktop App (Tauri 2)

Lightweight native desktop shell wrapping Actuator Studio (`actuator/ui/static/`) and managing the local FastAPI + SSE backend (`actuator serve`) across **macOS**, **Windows**, and **Linux**.

## What the Desktop Shell Adds

- **Single-instance lock:** Opening Actuator a second time focuses the existing window rather than spawning a duplicate server.
- **Managed backend + auto-token handshake:** Binds a free loopback port with a fresh cryptographic bearer token and injects the connection into the WebView automatically.
- **First-launch environment bootstrap:** Provisions an isolated Actuator Python environment (bundling the lightweight `documents` reader by default) and streams real-time progress to the UI.
- **Keep-running on window close:** Closing the window while training or exporting is active keeps the job running in the background with system tray status until it completes.
- **Sleep inhibition:** Prevents idle system sleep while a GPU or Apple Silicon training job is active, and releases the lock immediately once jobs finish.
- **Remote GPU attach:** Connect the desktop app directly to a remote workstation running `actuator serve --host 0.0.0.0 --allow-remote` from **Server & Hardware**.

## Prerequisites

- **Rust toolchain** (`rustup` / `cargo` 1.77+)
- **Node.js 20+** and `npm`
- **Platform SDKs:**
  - **macOS:** Xcode Command Line Tools (`xcode-select --install`)
  - **Windows:** Visual Studio Build Tools (C++ workload) + WebView2 Runtime (pre-installed on Windows 11)
  - **Linux (Debian/Ubuntu):** `libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf`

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

## Production Installers

### macOS (`arm64` `.dmg`)

```bash
cd desktop
npm run build:macos
# Output: desktop/src-tauri/target/aarch64-apple-darwin/release/bundle/dmg/
```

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
