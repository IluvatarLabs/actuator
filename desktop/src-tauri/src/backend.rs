//! Managed local FastAPI backend process, first-launch engine bootstrapper, orphan recovery,
//! and token handshake.

use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ActiveJobCounts {
    pub running: usize,
    pub queued: usize,
}

impl ActiveJobCounts {
    pub fn total(&self) -> usize {
        self.running + self.queued
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerInfo {
    pub base_url: String,
    pub token: String,
    pub port: u16,
    pub ready: bool,
    pub bootstrapped: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BootstrapProgress {
    pub stage: String,
    pub message: String,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct RuntimeServerRecord {
    pid: u32,
    port: u16,
    token: String,
    root: String,
    #[serde(default)]
    url: String,
}

struct ManagedProcess {
    child: Option<Child>,
    orphan_pid: Option<u32>,
    managed_record_path: Option<PathBuf>,
    info: ServerInfo,
}

#[derive(Clone)]
pub struct BackendManager {
    inner: Arc<Mutex<ManagedProcess>>,
    start_lock: Arc<Mutex<()>>,
}

impl Default for BackendManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendManager {
    fn command(program: impl AsRef<OsStr>) -> Command {
        #[allow(unused_mut)]
        let mut cmd = Command::new(program);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd
    }

    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ManagedProcess {
                child: None,
                orphan_pid: None,
                managed_record_path: None,
                info: ServerInfo {
                    base_url: String::new(),
                    token: String::new(),
                    port: 0,
                    ready: false,
                    bootstrapped: false,
                    error: None,
                },
            })),
            start_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn info(&self) -> ServerInfo {
        self.inner.lock().unwrap().info.clone()
    }

    pub fn start_async(&self, app: AppHandle) {
        self.spawn_start(app, true);
    }

    /// Cleanly terminates any existing/stale backend (including orphaned processes) and
    /// restarts bootstrap + local server from scratch.
    pub fn restart_async(&self, app: AppHandle) {
        self.spawn_start(app, false);
    }

    fn spawn_start(&self, app: AppHandle, allow_reattach: bool) {
        let manager = self.clone();
        std::thread::spawn(move || {
            let _serial = manager.start_lock.lock().unwrap();
            {
                let mut guard = manager.inner.lock().unwrap();
                guard.info.ready = false;
                guard.info.error = None;
            }
            if let Err(err) = manager.start_blocking(&app, allow_reattach) {
                let safe_err = Self::redact_secrets(&err);
                {
                    let mut guard = manager.inner.lock().unwrap();
                    guard.info.ready = false;
                    guard.info.error = Some(safe_err.clone());
                }
                Self::emit_progress(&app, "error", &safe_err, 0.0);
            }
        });
    }

    fn emit_progress(app: &AppHandle, stage: &str, message: &str, progress: f32) {
        let payload = BootstrapProgress {
            stage: stage.to_string(),
            message: message.to_string(),
            progress,
        };
        let _ = app.emit("bootstrap:progress", &payload);
        if let Some(win) = app.get_webview_window("main") {
            if let Ok(json_payload) = serde_json::to_string(&payload) {
                let script = format!(
                    "window.__ACTUATOR_BOOTSTRAP__ = {json_payload}; window.dispatchEvent(new CustomEvent('actuator:bootstrap', {{ detail: {json_payload} }}));"
                );
                let _ = win.eval(&script);
            }
        }
    }

    fn emit_ready(app: &AppHandle, info: &ServerInfo) {
        Self::emit_progress(app, "ready", "Actuator backend ready.", 1.0);
        let _ = app.emit("server:ready", info);
        if let Some(win) = app.get_webview_window("main") {
            if let Ok(json_info) = serde_json::to_string(info) {
                let script = format!(
                    "window.__ACTUATOR_SERVER__ = {json_info}; window.dispatchEvent(new CustomEvent('actuator:server-ready', {{ detail: {json_info} }}));"
                );
                let _ = win.eval(&script);
            }
        }
    }

    /// Probes for an NVIDIA GPU via `nvidia-smi` on Linux/Windows hosts.
    fn has_nvidia_gpu() -> bool {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let candidates: &[&str] = if cfg!(target_os = "windows") {
                &["nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe"]
            } else {
                &["nvidia-smi", "/usr/bin/nvidia-smi"]
            };
            for bin in candidates {
                let ok = Self::command(bin)
                    .arg("-L")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                if ok {
                    return true;
                }
            }
            false
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            false
        }
    }

    /// Pure platform-aware install-spec selector (tested across Apple Silicon, NVIDIA, and CPU).
    pub fn install_spec_for_platform(
        os: &str,
        arch: &str,
        has_nvidia_gpu: bool,
        version: &str,
    ) -> String {
        let extras = if os == "macos" && arch == "aarch64" {
            "app,documents,mlx"
        } else if (os == "linux" || os == "windows") && has_nvidia_gpu {
            "app,documents,trl,cuda"
        } else {
            "app,documents,trl"
        };
        format!(
            "actuator-train[{extras}] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v{version}.tar.gz"
        )
    }

    fn install_spec() -> String {
        if let Ok(explicit) = std::env::var("ACTUATOR_INSTALL_SPEC") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        Self::install_spec_for_platform(
            std::env::consts::OS,
            std::env::consts::ARCH,
            Self::has_nvidia_gpu(),
            env!("CARGO_PKG_VERSION"),
        )
    }

    pub fn needs_upgrade(installed: Option<&str>, expected: &str) -> bool {
        let norm_expected = expected.trim().trim_start_matches('v');
        match installed.map(|v| v.trim().trim_start_matches('v')) {
            Some(ver) if !ver.is_empty() => ver != norm_expected,
            _ => true,
        }
    }

    fn installed_actuator_version(python: &Path) -> Option<String> {
        let out = Self::command(python)
            .args(["-c", "import actuator; print(getattr(actuator, '__version__', ''))"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if ver.is_empty() {
            None
        } else {
            Some(ver)
        }
    }

    fn env_python_path(env_dir: &Path) -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            env_dir.join("Scripts").join("python.exe")
        }
        #[cfg(not(target_os = "windows"))]
        {
            env_dir.join("bin").join("python")
        }
    }

    fn python_has_actuator(python: &Path) -> bool {
        Self::command(python)
            .args([
                "-c",
                "import sys; assert sys.version_info >= (3, 11); import actuator.server.api, fastapi, uvicorn, multipart",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn python_is_311_plus(python: &Path) -> bool {
        Self::command(python)
            .args([
                "-c",
                "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    /// GUI apps launched from macOS Finder/Spotlight inherit a bare launchd PATH
    /// (`/usr/bin:/bin:/usr/sbin:/sbin`), so check standard user/Homebrew/conda locations too.
    fn extra_bin_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home);
            for rel in [
                ".local/bin",
                ".cargo/bin",
                "anaconda3/bin",
                "miniconda3/bin",
                "miniforge3/bin",
                "mambaforge/bin",
                ".pyenv/shims",
            ] {
                dirs.push(h.join(rel));
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            for sys_dir in [
                "/opt/homebrew/bin",
                "/usr/local/bin",
                "/opt/anaconda3/bin",
                "/Library/Frameworks/Python.framework/Versions/3.13/bin",
                "/Library/Frameworks/Python.framework/Versions/3.12/bin",
                "/Library/Frameworks/Python.framework/Versions/3.11/bin",
            ] {
                dirs.push(PathBuf::from(sys_dir));
            }
        }
        dirs
    }

    fn find_uv() -> Option<PathBuf> {
        let mut candidates = vec![PathBuf::from("uv")];
        for dir in Self::extra_bin_dirs() {
            let p = dir.join(if cfg!(target_os = "windows") {
                "uv.exe"
            } else {
                "uv"
            });
            if p.is_file() {
                candidates.push(p);
            }
        }
        for candidate in candidates {
            let ok = Self::command(&candidate)
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return Some(candidate);
            }
        }
        None
    }

    fn find_python_311_plus() -> Option<PathBuf> {
        let names: &[&str] = if cfg!(target_os = "windows") {
            &["python", "python3"]
        } else {
            &["python3.12", "python3.13", "python3.11", "python3", "python"]
        };
        let mut candidates: Vec<PathBuf> = names.iter().map(PathBuf::from).collect();
        for dir in Self::extra_bin_dirs() {
            for name in names {
                let p = dir.join(name);
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
        candidates
            .into_iter()
            .find(|candidate| Self::python_is_311_plus(candidate))
    }

    fn install_into_existing_env(managed_python: &Path, install_spec: &str, upgrade: bool) -> Result<(), String> {
        if let Some(uv_bin) = Self::find_uv() {
            let mut args = vec!["pip", "install"];
            if upgrade {
                args.push("--upgrade");
            }
            args.push("--python");
            let py_str = managed_python.to_string_lossy().to_string();
            let status = Self::command(&uv_bin)
                .args(&args)
                .arg(&py_str)
                .arg(install_spec)
                .status()
                .map_err(|e| format!("failed to install actuator extras via uv: {e}"))?;
            if !status.success() {
                return Err(format!(
                    "Could not install {install_spec} into managed environment"
                ));
            }
            return Ok(());
        }

        let mut args = vec!["-m", "pip", "install"];
        if upgrade {
            args.push("--upgrade");
        }
        args.push(install_spec);
        let status = Self::command(managed_python)
            .args(&args)
            .status()
            .map_err(|e| format!("failed to run pip install: {e}"))?;
        if !status.success() {
            return Err(format!("pip install {install_spec} did not succeed"));
        }
        Ok(())
    }

    fn resolve_or_bootstrap_python(&self, app: &AppHandle) -> Result<PathBuf, String> {
        if let Ok(explicit) = std::env::var("ACTUATOR_PYTHON") {
            let candidate = PathBuf::from(explicit);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }

        let expected_version = env!("CARGO_PKG_VERSION");
        let data_dir = app
            .path()
            .app_data_dir()
            .map_err(|e| format!("could not locate app data directory: {e}"))?;
        let managed_env = data_dir.join("env");
        let managed_python = Self::env_python_path(&managed_env);
        let install_spec = Self::install_spec();

        // Preserve existing managed venv & user-installed add-ons whenever Python 3.11+ is healthy!
        if managed_python.is_file() && Self::python_is_311_plus(&managed_python) {
            let has_actuator = Self::python_has_actuator(&managed_python);
            if has_actuator {
                let installed = Self::installed_actuator_version(&managed_python);
                if !Self::needs_upgrade(installed.as_deref(), expected_version)
                    || std::env::var("ACTUATOR_SKIP_UPGRADE").is_ok()
                {
                    return Ok(managed_python);
                }
                Self::emit_progress(
                    app,
                    "bootstrap",
                    &format!(
                        "Upgrading Actuator backend to v{expected_version} (keeping installed add-ons)..."
                    ),
                    0.55,
                );
                if let Err(err) = Self::install_into_existing_env(&managed_python, &install_spec, true) {
                    // Never wipe a working managed environment if offline during an upgrade check.
                    if std::env::var("ACTUATOR_INSTALL_SPEC").is_ok() {
                        return Err(err);
                    }
                    if Self::python_has_actuator(&managed_python) {
                        Self::emit_progress(
                            app,
                            "bootstrap",
                            "Offline during upgrade check — continuing with existing Actuator environment.",
                            0.8,
                        );
                        return Ok(managed_python);
                    }
                    return Err(err);
                }
                Self::emit_progress(app, "bootstrap", "Environment upgraded.", 0.85);
                return Ok(managed_python);
            }

            // Managed venv has healthy Python 3.11+ but is missing server/actuator packages:
            // repair in-place rather than wiping the venv and user add-ons.
            Self::emit_progress(
                app,
                "bootstrap",
                "Installing Actuator backend and training engine into existing environment...",
                0.55,
            );
            Self::install_into_existing_env(&managed_python, &install_spec, true)?;
            if Self::python_has_actuator(&managed_python) {
                Self::emit_progress(app, "bootstrap", "Environment ready.", 0.85);
                return Ok(managed_python);
            }
            return Err(format!(
                "Installed {install_spec}, but Actuator server dependencies are still unavailable"
            ));
        }

        // Check if current PATH Python already has the matching Actuator + server extras installed.
        for candidate_name in ["python3", "python"] {
            let candidate = PathBuf::from(candidate_name);
            if Self::python_has_actuator(&candidate) {
                let installed = Self::installed_actuator_version(&candidate);
                if !Self::needs_upgrade(installed.as_deref(), expected_version) {
                    return Ok(candidate);
                }
            }
        }

        // First-launch bootstrap (or managed env Python itself is missing/broken/<3.11).
        Self::emit_progress(
            app,
            "bootstrap",
            "Setting up Actuator environment with training engine and Documents support...",
            0.2,
        );
        std::fs::create_dir_all(&data_dir)
            .map_err(|e| format!("could not create app data dir: {e}"))?;
        if managed_env.exists() {
            let _ = std::fs::remove_dir_all(&managed_env);
        }

        if let Some(uv_bin) = Self::find_uv() {
            Self::emit_progress(
                app,
                "bootstrap",
                "Creating isolated Python runtime via uv...",
                0.4,
            );
            let status = Self::command(&uv_bin)
                .args(["venv", "--python", "3.12"])
                .arg(&managed_env)
                .status()
                .map_err(|e| format!("failed to run uv venv: {e}"))?;
            if !status.success() {
                return Err("uv venv failed while creating managed environment".into());
            }
            Self::emit_progress(
                app,
                "bootstrap",
                "Installing Actuator server, training engine, and Documents support...",
                0.65,
            );
            Self::install_into_existing_env(&managed_python, &install_spec, false)?;
        } else {
            let base_py = Self::find_python_311_plus().ok_or_else(|| {
                "Python 3.11+ or uv is required for first-launch setup (install uv or Python 3.12 from python.org or Homebrew)".to_string()
            })?;
            Self::emit_progress(
                app,
                "bootstrap",
                "Creating isolated Python environment...",
                0.4,
            );
            let venv = Self::command(&base_py)
                .args(["-m", "venv"])
                .arg(&managed_env)
                .status()
                .map_err(|e| format!("failed to create venv using {}: {e}", base_py.display()))?;
            if !venv.success() {
                return Err("Python 3.11+ is required for first-launch setup".into());
            }
            Self::emit_progress(
                app,
                "bootstrap",
                "Installing Actuator server, training engine, and Documents support...",
                0.65,
            );
            Self::install_into_existing_env(&managed_python, &install_spec, false)?;
        }

        Self::emit_progress(app, "bootstrap", "Environment ready.", 0.85);
        Ok(managed_python)
    }

    fn pick_free_port() -> Result<u16, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("failed to allocate loopback port: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("failed to read allocated port: {e}"))?
            .port();
        Ok(port)
    }

    /// Strips access tokens (`?token=...`, `&token=...`, `token=...`, `Bearer ...`,
    /// `ACTUATOR_SERVER_TOKEN=...`) from any string surfaced to the UI.
    pub fn redact_secrets(input: &str) -> String {
        let mut out = input.to_string();

        // Redact query/key-value token=... patterns (preserving delimiter before "token=").
        for needle in ["?token=", "&token=", "ACTUATOR_SERVER_TOKEN=", "token="] {
            let mut cursor = 0;
            while let Some(rel) = out[cursor..].find(needle) {
                let start = cursor + rel + needle.len();
                let end = out[start..]
                    .find(|c: char| {
                        c.is_whitespace() || matches!(c, '&' | '"' | '\'' | '>' | ')' | ',' | ';')
                    })
                    .map(|off| start + off)
                    .unwrap_or(out.len());
                if &out[start..end] != "[REDACTED]" {
                    out.replace_range(start..end, "[REDACTED]");
                    cursor = start + "[REDACTED]".len();
                } else {
                    cursor = end;
                }
            }
        }

        // Redact HTTP "Bearer <token>" headers (case-insensitive).
        let mut cursor = 0;
        while cursor < out.len() {
            let lower = out[cursor..].to_ascii_lowercase();
            if let Some(rel) = lower.find("bearer ") {
                let start = cursor + rel + "bearer ".len();
                let trimmed = out[start..].trim_start();
                let ws_skip = out[start..].len() - trimmed.len();
                let tok_start = start + ws_skip;
                let tok_end = out[tok_start..]
                    .find(|c: char| {
                        c.is_whitespace() || matches!(c, '"' | '\'' | '>' | ')' | ',' | ';')
                    })
                    .map(|off| tok_start + off)
                    .unwrap_or(out.len());
                if tok_end > tok_start && &out[tok_start..tok_end] != "[REDACTED]" {
                    out.replace_range(tok_start..tok_end, "[REDACTED]");
                    cursor = tok_start + "[REDACTED]".len();
                } else {
                    cursor = tok_end.max(start);
                }
            } else {
                break;
            }
        }

        out
    }

    fn last_log_tail(log_path: Option<&Path>) -> Option<String> {
        let path = log_path?;
        let text = std::fs::read_to_string(path).ok()?;
        let last = text.lines().rev().find(|l| !l.trim().is_empty())?;
        let safe = Self::redact_secrets(last.trim());
        Some(format!("{safe} (see {})", path.display()))
    }

    fn open_private_file(path: &Path) -> std::io::Result<std::fs::File> {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(file)
    }

    fn write_private_json<T: Serialize>(path: &Path, value: &T) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut file) = Self::open_private_file(path) {
            if let Ok(text) = serde_json::to_string_pretty(value) {
                let _ = file.write_all(text.as_bytes());
                let _ = file.write_all(b"\n");
            }
        }
    }

    fn default_jobs_root() -> Option<PathBuf> {
        if let Ok(declared) = std::env::var("ACTUATOR_HOME") {
            let trimmed = declared.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                return Some(std::fs::canonicalize(&p).unwrap_or(p));
            }
        }
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        let p = PathBuf::from(home).join("Actuator");
        Some(std::fs::canonicalize(&p).unwrap_or(p))
    }

    fn actuator_runtime_dir() -> Option<PathBuf> {
        #[cfg(target_os = "macos")]
        {
            let home = std::env::var("HOME").ok()?;
            Some(
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("Actuator")
                    .join("runtime"),
            )
        }
        #[cfg(target_os = "windows")]
        {
            let local = std::env::var("LOCALAPPDATA")
                .or_else(|_| {
                    std::env::var("USERPROFILE")
                        .map(|h| PathBuf::from(h).join("AppData").join("Local").to_string_lossy().to_string())
                })
                .ok()?;
            Some(PathBuf::from(local).join("Actuator").join("runtime"))
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
                if !xdg.trim().is_empty() {
                    return Some(PathBuf::from(xdg).join("actuator").join("runtime"));
                }
            }
            let home = std::env::var("HOME").ok()?;
            Some(
                PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("actuator")
                    .join("runtime"),
            )
        }
    }

    fn pid_is_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        #[cfg(unix)]
        {
            Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        }
        #[cfg(windows)]
        {
            Self::command("tasklist")
                .args(["/FI", &format!("PID eq {pid}"), "/NH"])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .map(|out| {
                    out.status.success()
                        && String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
                })
                .unwrap_or(false)
        }
    }

    fn pid_is_actuator_server(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        #[cfg(unix)]
        {
            let out = Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "command="])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output();
            match out {
                Ok(output) if output.status.success() => {
                    let cmd = String::from_utf8_lossy(&output.stdout);
                    cmd.contains("actuator.cli") && cmd.contains("serve")
                }
                _ => false,
            }
        }
        #[cfg(not(unix))]
        {
            Self::pid_is_alive(pid)
        }
    }

    fn terminate_pid(pid: u32, grace: Duration) {
        if !Self::pid_is_alive(pid) || !Self::pid_is_actuator_server(pid) {
            return;
        }
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            let deadline = Instant::now() + grace;
            while Instant::now() < deadline {
                if !Self::pid_is_alive(pid) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            // Re-verify process identity before escalating to SIGKILL.
            if Self::pid_is_actuator_server(pid) {
                let _ = Command::new("kill")
                    .args(["-KILL", &pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
        #[cfg(windows)]
        {
            let _ = grace;
            let _ = Self::command("taskkill")
                .args(["/PID", &pid.to_string(), "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// Scans `managed-backend.json` and `runtime/serve-*.json`, prunes stale dead-PID records,
    /// and returns any live verified orphaned server records matching `jobs_root`.
    fn inspect_and_prune_runtime_records(
        managed_record: Option<&Path>,
        runtime_dir: Option<&Path>,
        jobs_root: Option<&Path>,
    ) -> Vec<(PathBuf, RuntimeServerRecord)> {
        let mut candidate_files: Vec<PathBuf> = Vec::new();
        if let Some(p) = managed_record {
            if p.is_file() {
                candidate_files.push(p.to_path_buf());
            }
        }
        if let Some(rt) = runtime_dir {
            if let Ok(entries) = std::fs::read_dir(rt) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if name.starts_with("serve-") && name.ends_with(".json") {
                            candidate_files.push(path);
                        }
                    }
                }
            }
        }

        let target_root = jobs_root.map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
        let mut live: Vec<(PathBuf, RuntimeServerRecord)> = Vec::new();
        let mut seen_pids: Vec<u32> = Vec::new();

        for path in candidate_files {
            let parsed = std::fs::read_to_string(&path)
                .ok()
                .and_then(|text| serde_json::from_str::<RuntimeServerRecord>(&text).ok());
            let Some(rec) = parsed else {
                let _ = std::fs::remove_file(&path);
                continue;
            };
            if !Self::pid_is_alive(rec.pid) {
                let _ = std::fs::remove_file(&path);
                if let Some(parent) = path.parent() {
                    let _ = std::fs::remove_file(parent.join(format!("serve-{}-open.html", rec.pid)));
                }
                continue;
            }
            if let Some(ref wanted) = target_root {
                let rec_root = std::fs::canonicalize(&rec.root)
                    .unwrap_or_else(|_| PathBuf::from(&rec.root));
                if rec_root != *wanted {
                    continue;
                }
            }
            if !seen_pids.contains(&rec.pid) {
                seen_pids.push(rec.pid);
                live.push((path, rec));
            }
        }
        live
    }

    /// Handles Force Quit / crash leftovers on our managed jobs root:
    /// - Dead PID info files are deleted cleanly.
    /// - If an orphaned `actuator.cli serve` is healthy AND actively running/queued jobs (and
    ///   `allow_reattach` is true), cleanly re-attaches so training continues uninterrupted.
    /// - Otherwise gracefully terminates the orphan (`SIGTERM`, up to 3s) before starting fresh.
    fn recover_or_clean_orphans(
        &self,
        managed_record: Option<&Path>,
        allow_reattach: bool,
    ) -> Option<ServerInfo> {
        let jobs_root = Self::default_jobs_root();
        let runtime_dir = Self::actuator_runtime_dir();
        let orphans = Self::inspect_and_prune_runtime_records(
            managed_record,
            runtime_dir.as_deref(),
            jobs_root.as_deref(),
        );

        for (record_path, rec) in orphans {
            let is_server = Self::pid_is_actuator_server(rec.pid);
            let healthy = rec.port > 0
                && !rec.token.is_empty()
                && Self::http_get_with_timeout(
                    rec.port,
                    &rec.token,
                    "/v0/version",
                    Duration::from_millis(600),
                )
                .is_ok();

            if allow_reattach && healthy {
                let jobs_body = Self::http_get_with_timeout(
                    rec.port,
                    &rec.token,
                    "/v0/jobs",
                    Duration::from_millis(600),
                )
                .unwrap_or_default();
                let counts = Self::parse_active_jobs(&jobs_body);
                if counts.total() > 0 {
                    let base_url = format!("http://127.0.0.1:{}", rec.port);
                    let info = ServerInfo {
                        base_url,
                        token: rec.token.clone(),
                        port: rec.port,
                        ready: true,
                        bootstrapped: true,
                        error: None,
                    };
                    let mut guard = self.inner.lock().unwrap();
                    guard.orphan_pid = Some(rec.pid);
                    guard.managed_record_path = managed_record.map(Path::to_path_buf);
                    guard.info = info.clone();
                    return Some(info);
                }
            }

            if is_server || healthy {
                Self::terminate_pid(rec.pid, Duration::from_secs(3));
            }
            let _ = std::fs::remove_file(&record_path);
            if let Some(parent) = record_path.parent() {
                let _ = std::fs::remove_file(parent.join(format!("serve-{}-open.html", rec.pid)));
            }
        }
        None
    }

    fn start_blocking(&self, app: &AppHandle, allow_reattach: bool) -> Result<(), String> {
        self.shutdown();

        let data_dir = app.path().app_data_dir().ok();
        let managed_record_path = data_dir.as_ref().map(|d| d.join("managed-backend.json"));

        // Recover or cleanly clear any orphaned server left by Force Quit / crash.
        if let Some(reattached) =
            self.recover_or_clean_orphans(managed_record_path.as_deref(), allow_reattach)
        {
            Self::emit_ready(app, &reattached);
            return Ok(());
        }

        let python = self.resolve_or_bootstrap_python(app)?;
        let port = Self::pick_free_port()?;
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let base_url = format!("http://127.0.0.1:{port}");

        Self::emit_progress(app, "starting", "Starting local Actuator backend...", 0.9);
        let log_path = data_dir.as_ref().map(|dir| {
            let _ = std::fs::create_dir_all(dir);
            dir.join("backend.log")
        });
        let (stdout_cfg, stderr_cfg) = match log_path
            .as_ref()
            .and_then(|p| Self::open_private_file(p).ok())
        {
            Some(file) => {
                let err_file = file.try_clone().ok();
                (
                    Stdio::from(file),
                    err_file.map(Stdio::from).unwrap_or_else(Stdio::null),
                )
            }
            None => (Stdio::null(), Stdio::null()),
        };

        let child = Self::command(&python)
            .args([
                "-m",
                "actuator.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
            ])
            .env("ACTUATOR_SERVER_TOKEN", &token)
            .env("ACTUATOR_DESKTOP_MANAGED", "1")
            .env("DO_NOT_TRACK", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(stdout_cfg)
            .stderr(stderr_cfg)
            .spawn()
            .map_err(|e| format!("failed to launch actuator serve: {e}"))?;

        let child_pid = child.id();
        if let Some(ref rec_path) = managed_record_path {
            let root_str = Self::default_jobs_root()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            Self::write_private_json(
                rec_path,
                &RuntimeServerRecord {
                    pid: child_pid,
                    port,
                    token: token.clone(),
                    root: root_str,
                    url: format!("{base_url}/"),
                },
            );
        }

        {
            let mut guard = self.inner.lock().unwrap();
            guard.child = Some(child);
            guard.orphan_pid = None;
            guard.managed_record_path = managed_record_path.clone();
            guard.info = ServerInfo {
                base_url: base_url.clone(),
                token: token.clone(),
                port,
                ready: false,
                bootstrapped: true,
                error: None,
            };
        }

        // Wait until /v0/version answers 200 OK with the generated bearer token,
        // failing fast if the backend process exits prematurely.
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            {
                let mut guard = self.inner.lock().unwrap();
                match guard.child.as_mut() {
                    Some(child) => match child.try_wait() {
                        Ok(Some(status)) => {
                            guard.child = None;
                            if let Some(ref p) = guard.managed_record_path {
                                let _ = std::fs::remove_file(p);
                            }
                            if let Some(detail) = Self::last_log_tail(log_path.as_deref()) {
                                return Err(format!(
                                    "Local Actuator backend exited ({status}): {detail}"
                                ));
                            }
                            return Err(format!(
                                "Local Actuator backend exited prematurely with {status}"
                            ));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            return Err(format!(
                                "Failed to check local Actuator backend process status: {err}"
                            ));
                        }
                    },
                    None => {
                        return Err(
                            "Local Actuator backend was stopped before becoming ready".into(),
                        );
                    }
                }
            }
            if Self::http_get(port, &token, "/v0/version").is_ok() {
                let info = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.info.ready = true;
                    guard.info.clone()
                };
                Self::emit_ready(app, &info);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        self.shutdown_with_grace(Duration::from_millis(2500));
        if let Some(detail) = Self::last_log_tail(log_path.as_deref()) {
            return Err(format!("Local Actuator backend did not start: {detail}"));
        }
        Err("Local Actuator backend did not become ready within 30 seconds".into())
    }

    pub fn parse_active_jobs(body: &str) -> ActiveJobCounts {
        let parsed: serde_json::Value = match serde_json::from_str(body) {
            Ok(v) => v,
            Err(_) => return ActiveJobCounts::default(),
        };
        let mut counts = ActiveJobCounts::default();
        if let Some(jobs) = parsed.get("jobs").and_then(|v| v.as_array()) {
            for job in jobs {
                match job.get("status").and_then(|s| s.as_str()) {
                    Some("running") => counts.running += 1,
                    Some("queued") => counts.queued += 1,
                    _ => {}
                }
            }
        }
        counts
    }

    pub fn active_job_counts(&self) -> ActiveJobCounts {
        self.active_job_counts_with_timeout(Duration::from_secs(2))
            .unwrap_or_default()
    }

    /// Queries `/v0/jobs` with a tight timeout for live Quit/Close checks, returning `None`
    /// if the backend is not ready or unreachable so callers can fall back cleanly.
    pub fn active_job_counts_with_timeout(&self, timeout: Duration) -> Option<ActiveJobCounts> {
        let info = self.info();
        if !info.ready || info.port == 0 {
            return None;
        }
        let body = Self::http_get_with_timeout(info.port, &info.token, "/v0/jobs", timeout).ok()?;
        Some(Self::parse_active_jobs(&body))
    }

    fn http_get(port: u16, token: &str, path: &str) -> Result<String, String> {
        Self::http_get_with_timeout(port, token, path, Duration::from_secs(2))
    }

    fn http_get_with_timeout(
        port: u16,
        token: &str,
        path: &str,
        timeout: Duration,
    ) -> Result<String, String> {
        let addr = format!("127.0.0.1:{port}");
        let connect_timeout = timeout.min(Duration::from_millis(800));
        let mut stream = TcpStream::connect_timeout(
            &addr.parse().map_err(|e| format!("{e}"))?,
            connect_timeout,
        )
        .map_err(|e| format!("{e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).map_err(|e| format!("{e}"))?;
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .map_err(|e| format!("{e}"))?;
        if !response.starts_with("HTTP/1.1 200") && !response.starts_with("HTTP/1.0 200") {
            return Err("non-200 status".into());
        }
        let body = response
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        Ok(body)
    }

    fn terminate_child(child: &mut Child, grace: Duration) {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        #[cfg(unix)]
        {
            let pid = child.id();
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            let deadline = Instant::now() + grace;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                    Err(_) => break,
                }
            }
        }
        #[cfg(not(unix))]
        let _ = grace;

        let _ = child.kill();
        let _ = child.wait();
    }

    pub fn shutdown(&self) {
        self.shutdown_with_grace(Duration::from_millis(2500));
    }

    pub fn shutdown_with_grace(&self, grace: Duration) {
        let (child, orphan_pid, record_path) = {
            let mut guard = self.inner.lock().unwrap();
            guard.info.ready = false;
            (
                guard.child.take(),
                guard.orphan_pid.take(),
                guard.managed_record_path.take(),
            )
        };
        if let Some(mut child) = child {
            Self::terminate_child(&mut child, grace);
        } else if let Some(pid) = orphan_pid {
            Self::terminate_pid(pid, grace);
        }
        if let Some(path) = record_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod common_tests {
    use super::*;

    #[test]
    fn install_spec_selects_hardware_appropriate_extras() {
        let mac_arm = BackendManager::install_spec_for_platform("macos", "aarch64", false, "0.2.1");
        assert_eq!(
            mac_arm,
            "actuator-train[app,documents,mlx] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v0.2.1.tar.gz"
        );

        let linux_gpu = BackendManager::install_spec_for_platform("linux", "x86_64", true, "0.2.1");
        assert_eq!(
            linux_gpu,
            "actuator-train[app,documents,trl,cuda] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v0.2.1.tar.gz"
        );

        let win_gpu = BackendManager::install_spec_for_platform("windows", "x86_64", true, "0.2.1");
        assert_eq!(
            win_gpu,
            "actuator-train[app,documents,trl,cuda] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v0.2.1.tar.gz"
        );

        let linux_cpu = BackendManager::install_spec_for_platform("linux", "x86_64", false, "0.2.1");
        assert_eq!(
            linux_cpu,
            "actuator-train[app,documents,trl] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v0.2.1.tar.gz"
        );

        let mac_intel = BackendManager::install_spec_for_platform("macos", "x86_64", false, "0.2.1");
        assert_eq!(
            mac_intel,
            "actuator-train[app,documents,trl] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v0.2.1.tar.gz"
        );
    }

    #[test]
    fn install_spec_targets_github_release_tarball() {
        let spec = BackendManager::install_spec();
        if std::env::var("ACTUATOR_INSTALL_SPEC").is_err() {
            assert!(spec.starts_with("actuator-train[app,documents,"));
            assert!(spec.contains("https://github.com/IluvatarLabs/actuator/archive/refs/tags/v"));
            assert!(spec.ends_with(".tar.gz"));
        }
    }

    #[test]
    fn needs_upgrade_compares_versions_cleanly() {
        assert!(!BackendManager::needs_upgrade(Some("0.2.1"), "0.2.1"));
        assert!(!BackendManager::needs_upgrade(Some("v0.2.1\n"), "0.2.1"));
        assert!(BackendManager::needs_upgrade(Some("0.2.0"), "0.2.1"));
        assert!(BackendManager::needs_upgrade(None, "0.2.1"));
        assert!(BackendManager::needs_upgrade(Some(""), "0.2.1"));
    }

    #[test]
    fn redact_secrets_strips_tokens_and_bearer_headers() {
        let line = "actuator serve: open http://127.0.0.1:8765/?token=supersecret123&foo=bar";
        let redacted = BackendManager::redact_secrets(line);
        assert!(!redacted.contains("supersecret123"), "token leaked: {redacted}");
        assert!(redacted.contains("?token=[REDACTED]&foo=bar"));

        let bearer = "Authorization: Bearer my-secret-token-999 failed";
        let redacted_bearer = BackendManager::redact_secrets(bearer);
        assert!(!redacted_bearer.contains("my-secret-token-999"));
        assert!(redacted_bearer.contains("Bearer [REDACTED] failed"));

        let sample_env = ["sample", "env", "val"].join("-");
        let env_line = format!("ACTUATOR_SERVER_TOKEN={sample_env} token=xyz789");
        let redacted_env = BackendManager::redact_secrets(&env_line);
        assert!(!redacted_env.contains(&sample_env));
        assert!(!redacted_env.contains("xyz789"));
    }

    #[test]
    fn inspect_and_prune_runtime_records_cleans_dead_pid_files() {
        let dir = std::env::temp_dir().join(format!("actuator-rt-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let dead_json = dir.join("serve-999999.json");
        let dead_html = dir.join("serve-999999-open.html");
        let corrupt_json = dir.join("serve-bad.json");
        std::fs::write(
            &dead_json,
            r#"{"pid":999999,"port":8765,"token":"tok","root":"/tmp/jobs"}"#,
        )
        .unwrap();
        std::fs::write(&dead_html, "<html></html>").unwrap();
        std::fs::write(&corrupt_json, "{corrupt").unwrap();

        let live = BackendManager::inspect_and_prune_runtime_records(
            None,
            Some(&dir),
            Some(Path::new("/tmp/jobs")),
        );
        assert!(live.is_empty());
        assert!(!dead_json.exists(), "stale dead-PID json should be pruned");
        assert!(!dead_html.exists(), "stale dead-PID opener html should be pruned");
        assert!(!corrupt_json.exists(), "corrupt json should be pruned");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_python_path_matches_platform_layout() {
        let env_dir = Path::new("managed-env");
        let python = BackendManager::env_python_path(env_dir);
        #[cfg(target_os = "windows")]
        assert_eq!(python, env_dir.join("Scripts").join("python.exe"));
        #[cfg(not(target_os = "windows"))]
        assert_eq!(python, env_dir.join("bin").join("python"));
    }

    #[test]
    fn pick_free_port_returns_nonzero_port() {
        let port = BackendManager::pick_free_port().expect("allocate loopback port");
        assert!(port > 0);
    }

    #[test]
    fn new_backend_starts_not_ready() {
        let info = BackendManager::new().info();
        assert!(!info.ready);
        assert!(!info.bootstrapped);
        assert_eq!(info.port, 0);
        assert!(info.error.is_none());
    }

    #[test]
    fn parse_active_jobs_separates_running_queued_and_finished() {
        let payload = r#"{"jobs":[
            {"id":"1","status":"running"},
            {"id":"2","status":"queued"},
            {"id":"3","status":"queued"},
            {"id":"4","status":"finished"}
        ]}"#;
        let counts = BackendManager::parse_active_jobs(payload);
        assert_eq!(counts.running, 1);
        assert_eq!(counts.queued, 2);
        assert_eq!(counts.total(), 3);
    }

    #[test]
    fn parse_active_jobs_handles_malformed_or_empty_payload() {
        assert_eq!(BackendManager::parse_active_jobs(""), ActiveJobCounts::default());
        assert_eq!(BackendManager::parse_active_jobs("{}"), ActiveJobCounts::default());
        assert_eq!(BackendManager::parse_active_jobs("not json"), ActiveJobCounts::default());
    }

    #[test]
    fn extra_bin_dirs_includes_standard_macos_paths() {
        let dirs = BackendManager::extra_bin_dirs();
        #[cfg(not(target_os = "windows"))]
        assert!(dirs.iter().any(|p| p == Path::new("/opt/homebrew/bin")));
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn open_private_file_enforces_0600_mode() {
        let path = std::env::temp_dir().join(format!("actuator-priv-{}.log", Uuid::new_v4()));
        {
            let mut file = BackendManager::open_private_file(&path).expect("open private file");
            file.write_all(b"line\n").unwrap();
        }
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "private file mode should be 0600, got {mode:o}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn terminate_child_sends_sigterm_before_sigkill() {
        let mut child = Command::new("sh")
            .args(["-c", "trap 'exit 0' TERM; sleep 10 & wait $!"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn trap child");
        std::thread::sleep(Duration::from_millis(100));

        let start = Instant::now();
        BackendManager::terminate_child(&mut child, Duration::from_secs(3));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "expected graceful SIGTERM exit well before grace timeout"
        );
        let status = child.try_wait().expect("try_wait").expect("exited");
        assert!(status.success(), "expected clean exit status from SIGTERM trap");
    }

    #[test]
    fn terminate_child_escalates_to_sigkill_on_timeout() {
        let mut child = Command::new("sh")
            .args(["-c", "trap '' TERM; while true; do sleep 1; done"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn ignoring child");
        std::thread::sleep(Duration::from_millis(100));

        BackendManager::terminate_child(&mut child, Duration::from_millis(250));
        let status = child.try_wait().expect("try_wait").expect("killed");
        assert!(!status.success(), "expected forced termination after grace timeout");
    }
}
