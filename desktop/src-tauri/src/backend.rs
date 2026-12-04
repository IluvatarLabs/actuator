//! Managed local FastAPI backend process, first-launch engine bootstrapper, and token handshake.

use serde::Serialize;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use uuid::Uuid;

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

struct ManagedProcess {
    child: Option<Child>,
    info: ServerInfo,
}

#[derive(Clone)]
pub struct BackendManager {
    inner: Arc<Mutex<ManagedProcess>>,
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
                info: ServerInfo {
                    base_url: String::new(),
                    token: String::new(),
                    port: 0,
                    ready: false,
                    bootstrapped: false,
                    error: None,
                },
            })),
        }
    }

    pub fn info(&self) -> ServerInfo {
        self.inner.lock().unwrap().info.clone()
    }

    pub fn start_async(&self, app: AppHandle) {
        let manager = self.clone();
        std::thread::spawn(move || {
            if let Err(err) = manager.start_blocking(&app) {
                {
                    let mut guard = manager.inner.lock().unwrap();
                    guard.info.ready = false;
                    guard.info.error = Some(err.clone());
                }
                let _ = app.emit(
                    "bootstrap:progress",
                    BootstrapProgress {
                        stage: "error".into(),
                        message: err,
                        progress: 0.0,
                    },
                );
            }
        });
    }

    fn emit_progress(app: &AppHandle, stage: &str, message: &str, progress: f32) {
        let _ = app.emit(
            "bootstrap:progress",
            BootstrapProgress {
                stage: stage.to_string(),
                message: message.to_string(),
                progress,
            },
        );
    }

    fn install_spec() -> String {
        if let Ok(explicit) = std::env::var("ACTUATOR_INSTALL_SPEC") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        format!(
            "actuator[app,documents] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v{}.tar.gz",
            env!("CARGO_PKG_VERSION")
        )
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
                "import actuator.server.api, fastapi, uvicorn, multipart",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn resolve_or_bootstrap_python(&self, app: &AppHandle) -> Result<PathBuf, String> {
        if let Ok(explicit) = std::env::var("ACTUATOR_PYTHON") {
            let candidate = PathBuf::from(explicit);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }

        let data_dir = app
            .path()
            .app_data_dir()
            .map_err(|e| format!("could not locate app data directory: {e}"))?;
        let managed_env = data_dir.join("env");
        let managed_python = Self::env_python_path(&managed_env);
        if managed_python.is_file() && Self::python_has_actuator(&managed_python) {
            return Ok(managed_python);
        }

        // Check if current PATH Python already has Actuator + server extras installed.
        for candidate_name in ["python3", "python"] {
            let candidate = PathBuf::from(candidate_name);
            if Self::python_has_actuator(&candidate) {
                return Ok(candidate);
            }
        }

        // First-launch bootstrap: create isolated environment with server + documents extras bundled.
        Self::emit_progress(
            app,
            "bootstrap",
            "Setting up Actuator environment with Documents support...",
            0.2,
        );
        std::fs::create_dir_all(&data_dir)
            .map_err(|e| format!("could not create app data dir: {e}"))?;

        let has_uv = Self::command("uv")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        let install_spec = Self::install_spec();
        if has_uv {
            Self::emit_progress(app, "bootstrap", "Creating isolated Python runtime via uv...", 0.4);
            let status = Self::command("uv")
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
                "Installing Actuator server and Documents reader (markitdown)...",
                0.65,
            );
            let install = Self::command("uv")
                .args([
                    "pip",
                    "install",
                    "--python",
                    &managed_python.to_string_lossy(),
                    &install_spec,
                ])
                .status()
                .map_err(|e| format!("failed to install actuator extras: {e}"))?;
            if !install.success() {
                return Err(format!("Could not install {install_spec} into managed environment"));
            }
        } else {
            let base_py = if cfg!(target_os = "windows") { "python" } else { "python3" };
            Self::emit_progress(app, "bootstrap", "Creating isolated Python environment...", 0.4);
            let venv = Self::command(base_py)
                .args(["-m", "venv"])
                .arg(&managed_env)
                .status()
                .map_err(|e| format!("failed to create venv using {base_py}: {e}"))?;
            if !venv.success() {
                return Err("Python 3.11+ is required for first-launch setup".into());
            }
            Self::emit_progress(
                app,
                "bootstrap",
                "Installing Actuator server and Documents reader (markitdown)...",
                0.65,
            );
            let pip = Self::command(&managed_python)
                .args(["-m", "pip", "install", &install_spec])
                .status()
                .map_err(|e| format!("failed to run pip install: {e}"))?;
            if !pip.success() {
                return Err(format!("pip install {install_spec} did not succeed"));
            }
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

    fn start_blocking(&self, app: &AppHandle) -> Result<(), String> {
        self.shutdown();
        let python = self.resolve_or_bootstrap_python(app)?;
        let port = Self::pick_free_port()?;
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let base_url = format!("http://127.0.0.1:{port}");

        Self::emit_progress(app, "starting", "Starting local Actuator backend...", 0.9);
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
            .env("DO_NOT_TRACK", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch actuator serve: {e}"))?;

        {
            let mut guard = self.inner.lock().unwrap();
            guard.child = Some(child);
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
                Self::emit_progress(app, "ready", "Actuator backend ready.", 1.0);
                let _ = app.emit("server:ready", &info);
                if let Some(win) = app.get_webview_window("main") {
                    if let Ok(json_info) = serde_json::to_string(&info) {
                        let script = format!("window.__ACTUATOR_SERVER__ = {json_info};");
                        let _ = win.eval(&script);
                    }
                }
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(200));
        }

        self.shutdown();
        Err("Local Actuator backend did not become ready within 30 seconds".into())
    }

    pub fn active_job_count(&self) -> usize {
        let info = self.info();
        if !info.ready || info.port == 0 {
            return 0;
        }
        let body = match Self::http_get(info.port, &info.token, "/v0/jobs") {
            Ok(text) => text,
            Err(_) => return 0,
        };
        let parsed: serde_json::Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => return 0,
        };
        parsed
            .get("jobs")
            .and_then(|v| v.as_array())
            .map(|jobs| {
                jobs.iter()
                    .filter(|j| {
                        matches!(
                            j.get("status").and_then(|s| s.as_str()),
                            Some("running") | Some("queued")
                        )
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    fn http_get(port: u16, token: &str, path: &str) -> Result<String, String> {
        let addr = format!("127.0.0.1:{port}");
        let mut stream = TcpStream::connect_timeout(
            &addr.parse().map_err(|e| format!("{e}"))?,
            Duration::from_millis(800),
        )
        .map_err(|e| format!("{e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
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
                    Ok(None) => std::thread::sleep(Duration::from_millis(50)),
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
        let child = {
            let mut guard = self.inner.lock().unwrap();
            guard.info.ready = false;
            guard.child.take()
        };
        if let Some(mut child) = child {
            Self::terminate_child(&mut child, Duration::from_secs(5));
        }
    }
}

#[cfg(test)]
mod common_tests {
    use super::*;

    #[test]
    fn install_spec_targets_github_release_tarball() {
        let spec = BackendManager::install_spec();
        if std::env::var("ACTUATOR_INSTALL_SPEC").is_err() {
            assert!(spec.starts_with("actuator[app,documents] @ https://github.com/IluvatarLabs/actuator/archive/refs/tags/v"));
            assert!(spec.ends_with(".tar.gz"));
        }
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
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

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
