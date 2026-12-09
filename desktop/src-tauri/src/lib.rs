// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! Actuator's desktop shell: one window around the product's screens, the local server behind it
//! (`backend`, `install`), and the platform's own window, menus, tray or menu-bar item, Dock,
//! notifications and files.
//!
//! What the page may invoke: `reveal_path`, `restart_backend`, `get_diagnostics`,
//! `set_run_in_front`, `get_server_info`, `check_for_update`, and the dialog plugin's `open` (the
//! folder picker of Settings). What it is sent, as DOM events on `window`:
//! `actuator:bootstrap`, `actuator:server-ready`, `actuator:menu` (`{ id }`), `actuator:quitting`
//! and `actuator:open-files` (`{ paths }`).

mod backend;
mod install;
mod logs;
mod power;
mod process;

use backend::{emit_page, ActiveJobCounts, BackendManager, Bootstrap, Job, ServerInfo};
use serde::Serialize;
use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use tauri::window::{ProgressBarState, ProgressBarStatus};
use tauri::{AppHandle, Manager, RunEvent, State, Url, WebviewWindowBuilder, WindowEvent, Wry};
use tauri_plugin_notification::{NotificationExt, PermissionState};

/// The argument that makes this program the keep-awake helper instead of the app (`power.rs`).
pub use power::FLAG as KEEP_AWAKE;

/// The keep-awake helper's whole life, for `main` given [`KEEP_AWAKE`]; its exit code.
pub fn keep_awake(args: &[std::ffi::OsString]) -> i32 {
    power::helper(args)
}

/// Where the macOS window buttons sit (logical px, Tauri's `traffic_light_position`): the close
/// button's left edge, and the inset that centres the buttons on the toolbar's 52 px row,
/// inside the floating sidebar's top band of the approved layout. Measured in the window on
/// macOS 26: with these values the buttons are 14 px square, 23 px apart, their tops 19 px down
/// (centre 26 px), the zoom button's right edge 84 px from the window's left edge.
#[cfg(target_os = "macos")]
const WINDOW_BUTTONS_X: f64 = 24.0;
#[cfg(target_os = "macos")]
const WINDOW_BUTTONS_Y: f64 = 28.0;
/// The space the buttons take, from the window's left edge to the zoom button's right edge, given
/// to the page as `--window-buttons-width`. Older macOS lays them 20 px apart, which leaves a few
/// pixels spare and never an overlap.
const WINDOW_BUTTONS_WIDTH: f64 = 84.0;
/// How often the shell reads the job list, for the Dock, notifications, sleep and menus.
const POLL: Duration = Duration::from_secs(2);
/// How long a quit that the system started (macOS Quit from the Dock, logging out) waits for an
/// idle server: the system gives the app no way to ask first, so a run is never stopped there.
const SYSTEM_QUIT_BOUND: Duration = Duration::from_secs(10);

/// What the window shows, as the page last said (`set_run_in_front`).
#[derive(Default)]
struct InFront {
    job_id: Option<String>,
    /// The ids of the Project and Run menu items that apply now, when the page lists them.
    actions: Option<Vec<String>>,
}

struct AppState {
    backend: BackendManager,
    quitting: AtomicBool,
    /// A quit or close question is on screen.
    asking: AtomicBool,
    in_front: Mutex<InFront>,
    /// The last job list read from the server.
    jobs: Mutex<Vec<Job>>,
    /// The Project and Run menu items, which apply only to what the window shows.
    context_menu: Vec<MenuItem<Wry>>,
    /// The page has asked for the server (`get_server_info`), so its listeners are attached.
    page_ready: AtomicBool,
    /// Files opened from the Dock, the file manager or a second launch, not yet given to the page.
    opened: Mutex<Vec<String>>,
    /// The tray item (Windows, Linux) or menu-bar item (macOS); `None` where it could not be
    /// made. Keep Running hides the window to it on Windows only ([`request_close`]).
    tray: Option<Tray>,
}

struct Tray {
    icon: TrayIcon<Wry>,
    /// Its first line: what the server says is training.
    status: MenuItem<Wry>,
}

fn platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        "linux"
    }
}

// ------------------------------------------------------------------ commands the page invokes

#[derive(Serialize)]
struct ServerInfoReply {
    #[serde(flatten)]
    info: ServerInfo,
    bootstrap: Option<Bootstrap>,
}

/// The server's address and key once it is ready, and the install's latest state, for a page that
/// loads after `actuator:server-ready` or `actuator:bootstrap` was sent (a reload, a fast attach).
#[tauri::command]
fn get_server_info(state: State<'_, AppState>) -> ServerInfoReply {
    state.page_ready.store(true, Ordering::SeqCst);
    ServerInfoReply { info: state.backend.info(), bootstrap: state.backend.bootstrap() }
}

/// Try Again: starts the server (installing first when needed). With a server up, starts it again,
/// so the settings it reads when it starts take effect (Settings' Restart Now): refused while a run
/// is queued or running, or when the server does not say, since stopping the server stops its runs.
#[tauri::command]
async fn restart_backend(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    if !state.backend.info().ready {
        state.backend.start_async(app);
        return Ok(());
    }
    match state.backend.active_now() {
        Ok(counts) if counts.total() == 0 => {}
        Ok(_) => return Err("A run is going on, so the server was not restarted. Restart it once the run has ended.".into()),
        Err(()) => return Err("The server did not say whether a run is going on, so it was not restarted.".into()),
    }
    state.backend.restart_async(app);
    Ok(())
}

/// The install and server logs, with every key removed, for Copy Diagnostics.
#[tauri::command]
fn get_diagnostics(state: State<'_, AppState>) -> String {
    state.backend.diagnostics()
}

/// Shows `path` in the file manager, selected where the platform can: `open -R` on macOS,
/// `explorer /select,` on Windows, the containing folder elsewhere. Nothing is ever opened with
/// its own app.
#[tauri::command]
fn reveal_path(path: String) -> Result<(), String> {
    let target = std::fs::canonicalize(&path)
        .map_err(|_| "That file or folder is no longer there.".to_string())?;
    let mut cmd = if cfg!(target_os = "macos") {
        let mut cmd = std::process::Command::new("open");
        cmd.arg("-R").arg(&target);
        cmd
    } else if cfg!(windows) {
        let mut select = std::ffi::OsString::from("/select,");
        select.push(target.as_os_str());
        let mut cmd = install::command("explorer");
        cmd.arg(select);
        cmd
    } else {
        let folder = if target.is_dir() { target.clone() } else { target.parent().unwrap_or(&target).to_path_buf() };
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(folder);
        cmd
    };
    cmd.spawn().map(|_| ()).map_err(|e| format!("The file manager could not be opened: {e}"))
}

/// GitHub's latest published release for Actuator.
const LATEST_RELEASE_URL: &str = "https://api.github.com/repos/IluvatarLabs/actuator/releases/latest";
/// How long an update check may wait for GitHub before giving up.
const UPDATE_CHECK_TIMEOUT: Duration = Duration::from_secs(6);
/// Hard cap on the release JSON body read from curl/wget (GitHub's response is ~10–30 KiB).
const MAX_UPDATE_BODY: u64 = 1024 * 1024;

/// Result of checking GitHub Releases for a newer version of Actuator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UpdateCheck {
    pub current: String,
    pub latest: Option<String>,
    pub update_available: bool,
    pub url: Option<String>,
    pub error: Option<String>,
}

impl UpdateCheck {
    fn failed(current: &str, message: impl Into<String>) -> Self {
        Self {
            current: current.to_string(),
            latest: None,
            update_available: false,
            url: None,
            error: Some(message.into()),
        }
    }
}

/// Checks GitHub Releases for a newer published version of Actuator.
/// Respects Offline mode, fails fast when offline or rate-limited, and never blocks the UI thread.
#[tauri::command]
async fn check_for_update() -> UpdateCheck {
    let current = install::APP_VERSION.to_string();
    match tauri::async_runtime::spawn_blocking(move || check_for_update_blocking(&current)).await {
        Ok(reply) => reply,
        Err(err) => UpdateCheck::failed(
            install::APP_VERSION,
            format!("The update check did not complete: {err}"),
        ),
    }
}

fn check_for_update_blocking(current: &str) -> UpdateCheck {
    if backend::offline_mode() {
        return UpdateCheck::failed(current, "Offline mode is on, so Actuator did not check for updates.");
    }
    match fetch_latest_release(current) {
        Ok((200, body)) => parse_release_json(current, &body),
        Ok((403 | 429, _)) => UpdateCheck::failed(current, "GitHub rate-limited the update check. Try again later."),
        Ok((404, _)) => UpdateCheck::failed(current, "No published release was found on GitHub yet."),
        Ok((status, _)) => UpdateCheck::failed(
            current,
            format!("GitHub returned HTTP {status} when checking for updates."),
        ),
        Err(msg) => UpdateCheck::failed(current, msg),
    }
}

enum BoundedError {
    NotFound,
    TimedOut,
    Failed(String),
}

fn run_bounded_output(mut cmd: Command, limit: Duration) -> Result<(std::process::ExitStatus, String), BoundedError> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                BoundedError::NotFound
            } else {
                BoundedError::Failed(e.to_string())
            }
        })?;
    let stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(stream) = stdout {
            let _ = stream.take(MAX_UPDATE_BODY).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let deadline = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(BoundedError::TimedOut);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => break Err(BoundedError::Failed(e.to_string())),
        }
    };
    let output = reader.join().unwrap_or_default();
    status.map(|s| (s, output))
}

/// Fetches the latest GitHub Release JSON using the system's `curl` (or `wget` fallback),
/// matching `install.rs` with zero extra TLS/HTTP crate weight.
fn fetch_latest_release(current: &str) -> Result<(u16, String), String> {
    let user_agent = format!("Actuator/{current}");
    let timeout_secs = UPDATE_CHECK_TIMEOUT.as_secs().to_string();
    let wall_limit = UPDATE_CHECK_TIMEOUT + Duration::from_secs(2);

    let mut curl = install::command("curl");
    curl.args([
        "-sSL",
        "--connect-timeout",
        "4",
        "--max-time",
        &timeout_secs,
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        &format!("User-Agent: {user_agent}"),
        "-w",
        "\n%{http_code}",
        LATEST_RELEASE_URL,
    ]);
    match run_bounded_output(curl, wall_limit) {
        Ok((status, out)) if status.success() => {
            let (body, code_str) = out
                .rsplit_once('\n')
                .ok_or_else(|| "GitHub returned an incomplete response.".to_string())?;
            let code = code_str
                .trim()
                .parse::<u16>()
                .map_err(|_| "GitHub returned an unreadable status code.".to_string())?;
            return Ok((code, body.to_string()));
        }
        Ok(_) | Err(BoundedError::TimedOut) => {
            return Err("Could not reach GitHub to check for updates. Check your internet connection.".into());
        }
        Err(BoundedError::Failed(e)) => {
            return Err(format!("Could not run curl to check for updates: {e}"));
        }
        Err(BoundedError::NotFound) => {}
    }

    let mut wget = install::command("wget");
    wget.args([
        "-qO-",
        &format!("--timeout={timeout_secs}"),
        "--tries=1",
        "--header=Accept: application/vnd.github+json",
        &format!("--header=User-Agent: {user_agent}"),
        LATEST_RELEASE_URL,
    ]);
    match run_bounded_output(wget, wall_limit) {
        Ok((status, body)) if status.success() => Ok((200, body)),
        Ok((status, _)) if status.code() == Some(8) => {
            Err("GitHub did not return a release right now. Try again later.".into())
        }
        Err(BoundedError::NotFound) => {
            Err("Actuator needs curl or wget to check for updates, and this computer has neither.".into())
        }
        Ok(_) | Err(BoundedError::TimedOut | BoundedError::Failed(_)) => {
            Err("Could not reach GitHub to check for updates. Check your internet connection.".into())
        }
    }
}

fn strip_v_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix('v').or_else(|| trimmed.strip_prefix('V')).unwrap_or(trimmed)
}

#[derive(Debug, PartialEq, Eq)]
enum PreId {
    Numeric(u64),
    Alpha(String),
}

impl Ord for PreId {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        match (self, other) {
            (PreId::Numeric(a), PreId::Numeric(b)) => a.cmp(b),
            (PreId::Alpha(a), PreId::Alpha(b)) => a.cmp(b),
            // SemVer 2.0.0 section 11.4.3: numeric identifiers always have lower precedence.
            (PreId::Numeric(_), PreId::Alpha(_)) => CmpOrdering::Less,
            (PreId::Alpha(_), PreId::Numeric(_)) => CmpOrdering::Greater,
        }
    }
}

impl PartialOrd for PreId {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedVersion {
    core: Vec<u64>,
    pre: Vec<PreId>,
}

impl Ord for ParsedVersion {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        let len = self.core.len().max(other.core.len());
        for i in 0..len {
            let a = self.core.get(i).copied().unwrap_or(0);
            let b = other.core.get(i).copied().unwrap_or(0);
            match a.cmp(&b) {
                CmpOrdering::Equal => {}
                ord => return ord,
            }
        }
        // SemVer 2.0.0 section 11.3: a release has higher precedence than a pre-release.
        match (self.pre.is_empty(), other.pre.is_empty()) {
            (true, true) => CmpOrdering::Equal,
            (true, false) => CmpOrdering::Greater,
            (false, true) => CmpOrdering::Less,
            (false, false) => self.pre.cmp(&other.pre),
        }
    }
}

impl PartialOrd for ParsedVersion {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

fn parse_version(raw: &str) -> Option<ParsedVersion> {
    let trimmed = strip_v_prefix(raw);
    if trimmed.is_empty() {
        return None;
    }
    let without_build = trimmed.split_once('+').map_or(trimmed, |(left, _)| left);
    let (core_str, pre_str) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    let core: Vec<u64> = core_str
        .split('.')
        .map(|part| (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())).then(|| part.parse::<u64>().ok()).flatten())
        .collect::<Option<_>>()?;
    if core.is_empty() {
        return None;
    }
    let pre = match pre_str {
        None => Vec::new(),
        Some("") => return None,
        Some(p) => p
            .split('.')
            .map(|id| {
                if id.is_empty() {
                    return None;
                }
                if id.bytes().all(|b| b.is_ascii_digit()) {
                    id.parse::<u64>().ok().map(PreId::Numeric)
                } else {
                    Some(PreId::Alpha(id.to_string()))
                }
            })
            .collect::<Option<Vec<_>>>()?,
    };
    Some(ParsedVersion { core, pre })
}

/// Returns true iff `candidate` is strictly newer than `current` by SemVer comparison.
fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_version(current), parse_version(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

fn parse_release_json(current: &str, body: &str) -> UpdateCheck {
    let parsed: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return UpdateCheck::failed(current, "GitHub returned an unreadable release response."),
    };
    let Some(tag_name) = parsed.get("tag_name").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) else {
        return UpdateCheck::failed(current, "The latest release on GitHub did not include a version tag.");
    };
    let latest = strip_v_prefix(tag_name).to_string();
    if parse_version(&latest).is_none() {
        return UpdateCheck::failed(
            current,
            format!("The latest release tag ({tag_name}) is not a valid version number."),
        );
    }
    let url = parsed
        .get("html_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|u| u.starts_with("https://") && !u.chars().any(char::is_control))
        .map(str::to_string)
        .or_else(|| {
            (!tag_name.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '?' | '#')))
                .then(|| format!("https://github.com/IluvatarLabs/actuator/releases/tag/{tag_name}"))
        });
    let update_available = is_newer_version(current, &latest);
    UpdateCheck { current: current.to_string(), latest: Some(latest), update_available, url, error: None }
}

/// The run the window shows (`null` for none), so the Project and Run menus enable what applies.
/// Takes `{ job_id }` or Tauri's usual `{ jobId }`, and optionally `actions`: the menu ids of the
/// Project and Run menus that apply now (the toolbar's own reading of the run), which the menus
/// then follow exactly, whatever `job_id` is. Without `actions` the shell reads the run's state
/// from the job list.
#[tauri::command]
fn set_run_in_front(app: AppHandle, state: State<'_, AppState>, request: tauri::ipc::Request<'_>) {
    let front = match request.body() {
        tauri::ipc::InvokeBody::Json(body) => InFront {
            job_id: body
                .get("job_id")
                .or_else(|| body.get("jobId"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            actions: body.get("actions").and_then(|v| v.as_array()).map(|ids| {
                ids.iter().filter_map(|id| id.as_str()).map(str::to_string).collect()
            }),
        },
        _ => InFront::default(),
    };
    *state.in_front.lock().unwrap() = front;
    update_context_menu(&app);
}

// ------------------------------------------------------------------ window

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn window_in_front(app: &AppHandle) -> bool {
    app.get_webview_window("main").is_some_and(|w| {
        w.is_visible().unwrap_or(false)
            && w.is_focused().unwrap_or(false)
            && !w.is_minimized().unwrap_or(false)
    })
}

/// Runs before the page's own scripts on every load: what the page needs before its first paint. `--window-buttons-width` is 0 where the system draws its own title bar.
fn init_script() -> String {
    let width = if cfg!(target_os = "macos") { WINDOW_BUTTONS_WIDTH } else { 0.0 };
    let desktop = serde_json::json!({ "platform": platform(), "version": install::APP_VERSION });
    format!(
        "window.__ACTUATOR_DESKTOP__ = Object.freeze({desktop});\n\
         (function () {{\n\
           var apply = function () {{ document.documentElement.style.setProperty('--window-buttons-width', '{width}px'); }};\n\
           if (document.documentElement) apply(); else document.addEventListener('readystatechange', apply, {{ once: true }});\n\
         }})();"
    )
}

/// Navigation stays on the app's own page: a dropped file or link never replaces it.
fn is_app_url(url: &Url, dev_url: Option<&Url>) -> bool {
    url.scheme() == "tauri"
        || url.host_str() == Some("tauri.localhost")
        || url.as_str() == "about:blank"
        || dev_url.is_some_and(|dev| dev.origin() == url.origin())
}

fn create_window(app: &AppHandle) -> tauri::Result<()> {
    let config = app
        .config()
        .app
        .windows
        .iter()
        .find(|w| w.label == "main")
        .cloned()
        .expect("tauri.conf.json declares the main window");
    let dev_url = tauri::is_dev().then(|| app.config().build.dev_url.clone()).flatten();
    #[allow(unused_mut)]
    let mut builder = WebviewWindowBuilder::from_config(app, &config)?
        .initialization_script(init_script())
        .on_navigation(move |url| is_app_url(url, dev_url.as_ref()));
    #[cfg(target_os = "macos")]
    {
        use tauri::window::{Effect, EffectState, EffectsBuilder};
        // The window is see-through so the system's sidebar material shows where the page lets it.
        builder = builder
            .traffic_light_position(tauri::LogicalPosition::new(WINDOW_BUTTONS_X, WINDOW_BUTTONS_Y))
            .transparent(true)
            .effects(
                EffectsBuilder::new()
                    .effect(Effect::Sidebar)
                    .state(EffectState::FollowsWindowActiveState)
                    .build(),
            );
    }
    builder.build()?;
    Ok(())
}

// ------------------------------------------------------------------ files opened with the app

fn files_in(args: impl IntoIterator<Item = String>) -> Vec<String> {
    args.into_iter().filter(|a| !a.starts_with('-') && std::path::Path::new(a).is_file()).collect()
}

/// A file dropped on the Dock icon, opened with the app, or given to a second launch starts a
/// project from it: the page gets `actuator:open-files` once it is listening and the server
/// is ready (the watcher sends what waits).
fn open_files(app: &AppHandle, paths: Vec<String>) {
    if paths.is_empty() {
        return;
    }
    // macOS can deliver the files a launch was asked to open before the app's setup has run.
    let Some(state) = app.try_state::<AppState>() else {
        OPENED_BEFORE_SETUP.lock().unwrap().extend(paths);
        return;
    };
    show_main_window(app);
    state.opened.lock().unwrap().extend(paths);
    send_opened_files(app);
}

static OPENED_BEFORE_SETUP: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn send_opened_files(app: &AppHandle) {
    let state = app.state::<AppState>();
    if !state.page_ready.load(Ordering::SeqCst) || !state.backend.info().ready {
        return;
    }
    let paths = std::mem::take(&mut *state.opened.lock().unwrap());
    if !paths.is_empty() {
        emit_page(app, "actuator:open-files", &serde_json::json!({ "paths": paths }), None);
    }
}

// ------------------------------------------------------------------ quit and close

/// What runs are going, as a sentence without its full stop: "1 run is training", "2 runs are
/// waiting to train", "1 run is training and 1 run is waiting".
fn doing(counts: ActiveJobCounts) -> String {
    let runs = |n: usize| if n == 1 { "1 run".to_string() } else { format!("{n} runs") };
    let is = |n: usize| if n == 1 { "is" } else { "are" };
    match (counts.running, counts.queued) {
        (0, 0) => "No run is training".into(),
        (r, 0) => format!("{} {} training", runs(r), is(r)),
        (0, q) => format!("{} {} waiting to train", runs(q), is(q)),
        (r, q) => format!("{} {} training and {} {} waiting", runs(r), is(r), runs(q), is(q)),
    }
}

/// What a question about stopping runs is asked for.
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    Quit,
    /// Closing the window, on Windows and Linux; `tray`: Keep Running hides it to the tray
    /// (Windows with a tray), else minimizes it.
    Close { tray: bool },
}

/// The question's sentence: what is going, what Stop and Quit does to it (a stopped run makes no
/// model, and keeps the checkpoints it saved, from which Resume carries on), and, for a close,
/// where Keep Running puts the window.
fn runs_sentence(counts: Option<ActiveJobCounts>, asked: Asked) -> String {
    let stop = match counts {
        None => "Actuator could not check whether a run is training. Stop and Quit stops any run that \
                 is, and no model is made from it. Any progress it saved stays in its folder, so \
                 Resume can carry on from it."
            .to_string(),
        Some(counts) if counts.total() == 1 => format!(
            "{}. Stop and Quit stops it now and no model is made from it. Any progress it saved \
             stays in its folder, so Resume can carry on from it.",
            doing(counts)
        ),
        Some(counts) => format!(
            "{}. Stop and Quit stops them now and no model is made from them. Any progress they \
             saved stays in their folders, so Resume can carry on from it.",
            doing(counts)
        ),
    };
    match asked {
        Asked::Quit => stop,
        Asked::Close { tray: true } => format!("{stop} Keep Running hides the window; Actuator stays in the tray."),
        Asked::Close { tray: false } => format!("{stop} Keep Running minimizes the window."),
    }
}

const KEEP_RUNNING: &str = "Keep Running";
const STOP_AND_QUIT: &str = "Stop and Quit";
/// Whether the dialog is GTK's (rfd's `gtk3` backend). Awaited, that gives back only `Ok` for its first
/// button and `Cancel` for its second or for a dismissal (rfd 0.18,
/// `backend/gtk3/message_dialog.rs`, `show_async`), where Windows' task dialog and macOS' alert
/// give back each button's label. So there the stopping answer is the first button, the one answer
/// a dismissal cannot give, and `Cancel` is read as the other: nothing is stopped.
const GTK: bool = cfg!(all(unix, not(target_os = "macos")));

/// The answer to a question whose one answer that stops something is its stop button.
#[derive(PartialEq)]
pub(crate) enum Choice {
    Keep,
    Stop,
    /// Escape or the dialog's close button on Windows: nothing changes. (On Linux it cannot be told
    /// from Keep, [`GTK`].)
    Dismissed,
}

/// Asks `sentence` with two buttons, `keep` the default on macOS and Windows (GTK's dialog, as rfd
/// makes it, has none). Only the `stop` button gives [`Choice::Stop`], on every platform ([`GTK`]).
/// The dialog plugin reports a dismissed dialog as its second button, so the dialog is shown with
/// rfd, the library the plugin wraps, the way the plugin shows it (`tauri-plugin-dialog`
/// `show_message_dialog`: made on the main thread, awaited off it). Called off the main thread.
pub(crate) fn ask(app: &AppHandle, title: &str, sentence: &str, keep: &str, stop: &str) -> Choice {
    show_main_window(app);
    let (tx, rx) = std::sync::mpsc::channel();
    let window = app.get_webview_window("main");
    let (title, sentence) = (title.to_string(), sentence.to_string());
    let (first, second) = if GTK { (stop, keep) } else { (keep, stop) };
    let (first, second) = (first.to_string(), second.to_string());
    let shown = app.run_on_main_thread(move || {
        let mut dialog = rfd::AsyncMessageDialog::new()
            .set_title(&title)
            .set_description(&sentence)
            .set_level(rfd::MessageLevel::Warning)
            .set_buttons(rfd::MessageButtons::OkCancelCustom(first, second));
        if let Some(window) = &window {
            dialog = dialog.set_parent(window);
        }
        let answer = dialog.show();
        std::thread::spawn(move || {
            let _ = tx.send(tauri::async_runtime::block_on(answer));
        });
    });
    if shown.is_err() {
        return Choice::Dismissed;
    }
    match rx.recv() {
        Ok(rfd::MessageDialogResult::Custom(label)) if label == stop => Choice::Stop,
        Ok(rfd::MessageDialogResult::Custom(label)) if label == keep => Choice::Keep,
        Ok(rfd::MessageDialogResult::Ok) if GTK => Choice::Stop,
        Ok(rfd::MessageDialogResult::Cancel) if GTK => Choice::Keep,
        _ => Choice::Dismissed,
    }
}

/// Says `sentence` with one OK button, over the window, and returns at once.
fn tell(app: &AppHandle, title: &str, sentence: &str) {
    show_main_window(app);
    let window = app.get_webview_window("main");
    let (title, sentence) = (title.to_string(), sentence.to_string());
    let _ = app.run_on_main_thread(move || {
        let mut dialog = rfd::AsyncMessageDialog::new()
            .set_title(&title)
            .set_description(&sentence)
            .set_level(rfd::MessageLevel::Error)
            .set_buttons(rfd::MessageButtons::Ok);
        if let Some(window) = &window {
            dialog = dialog.set_parent(window);
        }
        let answer = dialog.show();
        std::thread::spawn(move || {
            let _ = tauri::async_runtime::block_on(answer);
        });
    });
}

/// Asks what to do about runs that would stop: Keep Running or Stop and Quit.
fn ask_about_runs(app: &AppHandle, counts: Option<ActiveJobCounts>, asked: Asked) -> Choice {
    ask(app, "Training is still running", &runs_sentence(counts, asked), KEEP_RUNNING, STOP_AND_QUIT)
}

/// What runs are active right now, asked of the server, never read from an earlier poll (a run
/// started a second ago counts). `None` when a server is up and did not say.
fn active_now(app: &AppHandle) -> Option<ActiveJobCounts> {
    app.state::<AppState>().backend.active_now().ok()
}

/// Quit (the menu, ⌘Q, the tray's Quit, the system's request): asks first when a run would stop.
fn request_quit(app: &AppHandle) {
    let state = app.state::<AppState>();
    if state.quitting.load(Ordering::SeqCst) || state.asking.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        let counts = active_now(&app);
        let quit = counts.is_some_and(|c| c.total() == 0)
            || ask_about_runs(&app, counts, Asked::Quit) == Choice::Stop;
        app.state::<AppState>().asking.store(false, Ordering::SeqCst);
        if quit {
            perform_quit(&app);
        }
    });
}

/// Closing the window on Windows and Linux: quits when nothing runs; else asks, and Keep Running
/// hides the window to the tray on Windows (minimizes it where the tray could not be made). On
/// Linux it always minimizes the window: a desktop can load the indicator library and still show
/// no icon (GNOME without its AppIndicator extension), and a window hidden there could only come
/// back by opening Actuator again. The tray item, where it shows, is a way back besides.
fn request_close(app: &AppHandle) {
    let state = app.state::<AppState>();
    if state.asking.swap(true, Ordering::SeqCst) {
        return;
    }
    let tray = cfg!(windows) && state.tray.is_some();
    let app = app.clone();
    std::thread::spawn(move || {
        let counts = active_now(&app);
        let choice = if counts.is_some_and(|c| c.total() == 0) {
            Choice::Stop
        } else {
            ask_about_runs(&app, counts, Asked::Close { tray })
        };
        app.state::<AppState>().asking.store(false, Ordering::SeqCst);
        match choice {
            Choice::Stop => perform_quit(&app),
            Choice::Keep => {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = if tray { window.hide() } else { window.minimize() };
                }
            }
            Choice::Dismissed => {}
        }
    });
}

/// The window hides, the page drops its streams, and the server stops (its runs first): asked,
/// then killed past [`backend::STOP_BOUND`]. The app exits once it is gone. If it cannot be
/// stopped, the app does not quit: the window comes back, its page reloaded, and says so.
fn perform_quit(app: &AppHandle) {
    let state = app.state::<AppState>();
    if state.quitting.swap(true, Ordering::SeqCst) {
        return;
    }
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.hide();
    }
    emit_page(app, "actuator:quitting", &serde_json::Value::Null, None);
    let app = app.clone();
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let _ = app.get_webview_window("main").map(|w| w.set_progress_bar(no_progress()));
        match state.backend.shutdown(backend::STOP_BOUND) {
            Ok(()) => app.exit(0),
            Err(sentence) => {
                state.quitting.store(false, Ordering::SeqCst);
                // The page dropped every connection for the quit; a reload makes it ask again.
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.reload();
                }
                tell(&app, "The run could not be stopped", &sentence);
            }
        }
    });
}

/// The app is exiting without going through [`perform_quit`]: on macOS, Quit from the Dock's menu
/// or logging out, which Tauri reports only as the exit, too late to ask. A run is left training
/// under its server, which the next launch attaches to, and the keep-awake helper keeps the
/// computer awake until it ends; an idle server is stopped.
fn exit_without_asking(app: &AppHandle) {
    let state = app.state::<AppState>();
    if state.quitting.swap(true, Ordering::SeqCst) {
        return;
    }
    state.backend.stop_starting();
    match state.backend.active_now() {
        Ok(counts) if counts.total() == 0 => {
            // Nothing can be said at this point; a server that will not stop is found running
            // by the next launch, which takes it over.
            let _ = state.backend.shutdown(SYSTEM_QUIT_BOUND);
        }
        _ => state.backend.detach(),
    }
}

// ------------------------------------------------------------------ the tray

/// The tray item on Windows and Linux, the menu-bar item on macOS: what is training (the
/// server's own counts), Show Actuator, and Quit Actuator, which asks as every Quit does. `None`
/// where it cannot be made.
fn build_tray(app: &AppHandle) -> Option<Tray> {
    #[cfg(target_os = "linux")]
    if !indicator_library() {
        eprintln!("Actuator: no tray, as this system has no indicator library (libayatana-appindicator3 or libappindicator3)");
        return None;
    }
    let made = (|| -> tauri::Result<Tray> {
        let status = MenuItem::with_id(app, "tray.status", "Starting Actuator…", false, None::<&str>)?;
        let menu = Menu::with_items(
            app,
            &[
                &status,
                &PredefinedMenuItem::separator(app)?,
                &MenuItem::with_id(app, "tray.show", "Show Actuator", true, None::<&str>)?,
                &MenuItem::with_id(app, "tray.quit", "Quit Actuator", true, None::<&str>)?,
            ],
        )?;
        let make_builder = |icon: Option<(tauri::image::Image<'_>, bool)>| {
            let mut builder = TrayIconBuilder::with_id("actuator")
                .menu(&menu)
                .tooltip("Actuator")
                // A click on the tray icon shows the window on Windows (the right button opens the
                // menu); on macOS a click opens the menu, as menu-bar items do.
                .show_menu_on_left_click(!cfg!(windows))
                .on_tray_icon_event(|tray, event| {
                    if cfg!(windows) {
                        if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                            show_main_window(tray.app_handle());
                        }
                    }
                });
            match icon {
                Some((image, true)) => {
                    builder = builder.icon_templated(image);
                }
                Some((image, false)) => {
                    builder = builder.icon(image);
                }
                None => {
                    builder = builder.title("Actuator");
                }
            }
            builder
        };
        #[cfg(target_os = "macos")]
        let preferred = (tauri::include_image!("icons/tray-template.png"), true);
        #[cfg(not(target_os = "macos"))]
        let preferred = (tauri::include_image!("icons/tray-color.png"), false);
        let icon = match make_builder(Some(preferred)).build(app) {
            Ok(icon) => icon,
            Err(_) => {
                let fallback = app.default_window_icon().cloned().map(|i| (i, false));
                make_builder(fallback).build(app)?
            }
        };
        Ok(Tray { icon, status })
    })();
    made.map_err(|e| eprintln!("Actuator: the tray could not be made: {e}")).ok()
}

/// Whether the indicator library the tray needs on Linux loads. The tray library looks for the
/// same four names and, finding none, panics, which a release build turns into an abort
/// (`libappindicator-sys`), so it is only made where one loads.
#[cfg(target_os = "linux")]
fn indicator_library() -> bool {
    ["libayatana-appindicator3.so.1", "libappindicator3.so.1", "libayatana-appindicator3.so", "libappindicator3.so"]
        .iter()
        .any(|name| {
            let name = std::ffi::CString::new(*name).expect("a library name");
            // SAFETY: dlopen of a library by name; a handle it gives is closed at once.
            unsafe {
                let handle = libc::dlopen(name.as_ptr(), libc::RTLD_LAZY);
                if handle.is_null() {
                    false
                } else {
                    libc::dlclose(handle);
                    true
                }
            }
        })
}

/// Sets the tray's first line (and its tooltip) when it changes.
fn show_status(state: &AppState, shown: &mut Option<String>, line: String) {
    if shown.as_deref() == Some(line.as_str()) {
        return;
    }
    if let Some(tray) = &state.tray {
        let _ = tray.status.set_text(&line);
        let _ = tray.icon.set_tooltip(Some(format!("Actuator — {line}")));
    }
    *shown = Some(line);
}

// ------------------------------------------------------------------ menus

fn build_menu(app: &AppHandle) -> tauri::Result<(Menu<Wry>, Vec<MenuItem<Wry>>)> {
    let item = |id: &str, label: &str, accel: Option<&str>| MenuItem::with_id(app, id, label, true, accel);
    let sep = || PredefinedMenuItem::separator(app);

    let new_project = item("new_project", "New Project", Some("CmdOrCtrl+N"))?;
    let show_settings = item("show_settings", "Settings…", Some("CmdOrCtrl+,"))?;
    let quit = item("quit", "Quit Actuator", Some("CmdOrCtrl+Q"))?;
    let reveal_label = if cfg!(target_os = "macos") {
        "Show in Finder"
    } else if cfg!(windows) {
        "Show in File Explorer"
    } else {
        "Show in Folder"
    };

    let edit = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &sep()?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;
    let view = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &item("command_palette", "Quick Search…", Some("CmdOrCtrl+K"))?,
            &sep()?,
            &item("toggle_sidebar", "Toggle Sidebar", Some("CmdOrCtrl+B"))?,
            &item("toggle_inspector", "Toggle Inspector", Some("Alt+CmdOrCtrl+0"))?,
            &sep()?,
            &item("view.every_setting", "Show Every Setting", Some("Alt+CmdOrCtrl+E"))?,
        ],
    )?;
    let go = Submenu::with_items(
        app,
        "Go",
        true,
        &[
            &item("stage_setup", "Setup", Some("CmdOrCtrl+1"))?,
            &item("stage_training", "Training", Some("CmdOrCtrl+2"))?,
            &item("stage_results", "Verdict", Some("CmdOrCtrl+3"))?,
            &item("stage_chat", "Chat", Some("CmdOrCtrl+4"))?,
            &item("stage_export", "Export", Some("CmdOrCtrl+5"))?,
            &sep()?,
            &item("show_models", "Starting Models", None)?,
            &item("show_addons", "Add-ons", None)?,
            &item("show_server", "This Computer", None)?,
        ],
    )?;
    // The Project and Run menus. ⌘↵ stays the page's: as a menu key it would also fire from Chat's
    // text field.
    let context = vec![
        item("project.new_run", "New Run…", None)?,
        item("project.train_again", "Train Again", None)?,
        item("project.compare", "Compare Runs", Some("CmdOrCtrl+D"))?,
        item("project.reveal", reveal_label, None)?,
        item("run.train", "Train", None)?,
        item("run.stop_keep", "Stop and Keep", None)?,
        item("run.cancel", "Cancel Training", Some("CmdOrCtrl+."))?,
        item("run.resume", "Resume", None)?,
        item("run.export", "Export…", None)?,
        item("run.push", "Push to Hugging Face…", None)?,
    ];
    let project = Submenu::with_items(
        app,
        "Project",
        true,
        &[&context[0], &context[1], &context[2], &sep()?, &context[3]],
    )?;
    let run = Submenu::with_items(
        app,
        "Run",
        true,
        &[&context[4], &context[5], &context[6], &context[7], &sep()?, &context[8], &context[9]],
    )?;
    // On macOS Close Window is in the File menu, where the system's own apps keep it, with ⌘W.
    let window = if cfg!(target_os = "macos") {
        Submenu::with_items(app, "Window", true, &[&PredefinedMenuItem::minimize(app, None)?])?
    } else {
        Submenu::with_items(
            app,
            "Window",
            true,
            &[&PredefinedMenuItem::minimize(app, None)?, &PredefinedMenuItem::close_window(app, None)?],
        )?
    };

    #[cfg(target_os = "macos")]
    let menu = {
        let app_menu = Submenu::with_items(
            app,
            "Actuator",
            true,
            &[
                &PredefinedMenuItem::about(app, Some("About Actuator"), None)?,
                &sep()?,
                &show_settings,
                &sep()?,
                &PredefinedMenuItem::hide(app, None)?,
                &PredefinedMenuItem::hide_others(app, None)?,
                &PredefinedMenuItem::show_all(app, None)?,
                &sep()?,
                &quit,
            ],
        )?;
        let file = Submenu::with_items(
            app,
            "File",
            true,
            &[&new_project, &sep()?, &PredefinedMenuItem::close_window(app, None)?],
        )?;
        Menu::with_items(app, &[&app_menu, &file, &edit, &view, &go, &project, &run, &window])?
    };
    #[cfg(not(target_os = "macos"))]
    let menu = {
        let file = Submenu::with_items(
            app,
            "File",
            true,
            &[&new_project, &sep()?, &show_settings, &sep()?, &quit],
        )?;
        Menu::with_items(app, &[&file, &edit, &view, &go, &project, &run, &window])?
    };
    Ok((menu, context))
}

/// Enables the Project and Run menu items that apply to what the window shows: the page's list
/// when it gave one, else the run's state in the job list (`ended` for how a finished run ended).
fn update_context_menu(app: &AppHandle) {
    let state = app.state::<AppState>();
    let enabled: Vec<bool> = {
        let front = state.in_front.lock().unwrap();
        let jobs = state.jobs.lock().unwrap();
        let job = front.job_id.as_ref().and_then(|id| jobs.iter().find(|j| &j.id == id));
        state
            .context_menu
            .iter()
            .map(|item| {
                let id = item.id().as_ref();
                match &front.actions {
                    Some(actions) => actions.iter().any(|a| a == id),
                    None => applies(id, job),
                }
            })
            .collect()
    };
    // No lock is held here: a menu change runs on the main thread, which may be waiting for one.
    for (item, on) in state.context_menu.iter().zip(enabled) {
        let _ = item.set_enabled(on);
    }
}

/// Whether a Project or Run menu item applies, read from the job list alone.
fn applies(id: &str, job: Option<&Job>) -> bool {
    let status = job.map(|j| j.status.as_str());
    let ended = job.and_then(|j| j.ended.as_deref());
    match id {
        "run.stop_keep" => status == Some("running"),
        "run.cancel" => matches!(status, Some("running" | "queued")),
        "run.export" | "run.push" => matches!(ended, Some("completed" | "stopped")),
        // The server's `resumable`: the resume command's own rule, read for this run now.
        "run.resume" => job.is_some_and(|j| j.resumable),
        _ => true,
    }
}

// ------------------------------------------------------------------ watching the jobs

fn format_window_title(counts: ActiveJobCounts) -> String {
    match (counts.running, counts.queued) {
        (0, 0) => "Actuator".to_string(),
        (r, 0) => format!("Actuator — Training ({r} active)"),
        (0, q) => format!("Actuator — {q} queued"),
        (r, q) => format!("Actuator — Training ({r} active, {q} queued)"),
    }
}

/// The sentence a notification gives for a job that has ended, from the server's own `ended`.
fn ended_sentence(job: &Job) -> String {
    let what = match job.kind.as_str() {
        "train" | "recipe" | "resume" => "Training",
        "search" => "The search",
        "eval" => "Judging",
        "merge" => "The merge",
        "abliterate" => "Removing refusals",
        "export" => "The export",
        "push" => "The upload to Hugging Face",
        _ => "The job",
    };
    let how = match job.ended.as_deref() {
        Some("completed") => "finished",
        Some("stopped") => "was stopped and kept",
        Some("cancelled") => "was cancelled",
        Some("refused") => "was refused",
        Some("failed") => "failed",
        Some("lost") => "stopped unexpectedly",
        _ => "ended",
    };
    format!("{what} {how}.")
}

fn no_progress() -> ProgressBarState {
    ProgressBarState { status: Some(ProgressBarStatus::None), progress: None }
}

/// The Dock or taskbar progress: the running job's measured fraction, nothing when none is
/// known yet (an empty bar would read as zero).
fn dock_progress(jobs: &[Job]) -> Option<u64> {
    jobs.iter()
        .find(|j| j.status == "running")
        .and_then(|j| j.fraction)
        .map(|f| (f.clamp(0.0, 1.0) * 100.0).round() as u64)
}

fn watch(app: AppHandle) {
    let mut title = ActiveJobCounts::default();
    let mut shown_progress: Option<Option<u64>> = None;
    let mut shown_status: Option<String> = None;
    let mut active: Option<HashSet<String>> = None;
    let mut asked_permission = false;
    let mut failures = 0;
    loop {
        std::thread::sleep(POLL);
        let state = app.state::<AppState>();
        if state.quitting.load(Ordering::SeqCst) {
            // A quit is stopping the server. One that cannot stop it leaves the app running, and
            // this goes on; the Dock or taskbar progress, cleared for the quit, is shown again.
            shown_progress = None;
            continue;
        }
        let jobs = match state.backend.jobs() {
            Ok(Some(jobs)) => jobs,
            Ok(None) => {
                let failed = state.backend.bootstrap().is_some_and(|b| b.stage == "error");
                let line = if failed { "Actuator's server is not running" } else { "Starting Actuator…" };
                show_status(&state, &mut shown_status, line.into());
                continue;
            }
            Err(()) => {
                failures += 1;
                if failures >= 3 && state.backend.server_gone() {
                    state.backend.lost(&app);
                    active = None;
                }
                show_status(&state, &mut shown_status, "Actuator's server is not answering".into());
                continue;
            }
        };
        failures = 0;
        let counts = backend::counts(&jobs);
        if counts.total() > 0 {
            state.backend.keep_awake();
        }
        show_status(&state, &mut shown_status, doing(counts));
        let window = app.get_webview_window("main");
        if counts != title {
            title = counts;
            if let Some(w) = &window {
                let _ = w.set_title(&format_window_title(counts));
            }
        }
        let progress = dock_progress(&jobs);
        if shown_progress != Some(progress) {
            shown_progress = Some(progress);
            if let Some(w) = &window {
                let _ = w.set_progress_bar(match progress {
                    Some(p) => ProgressBarState { status: Some(ProgressBarStatus::Normal), progress: Some(p) },
                    None => no_progress(),
                });
            }
        }
        let now: HashSet<String> = jobs.iter().filter(|j| j.active()).map(|j| j.id.clone()).collect();
        if !now.is_empty() && !asked_permission {
            asked_permission = true;
            let notifications = app.notification();
            if !matches!(notifications.permission_state(), Ok(PermissionState::Granted)) {
                let _ = notifications.request_permission();
            }
        }
        if let Some(before) = &active {
            let in_front = window_in_front(&app);
            for job in jobs.iter().filter(|j| before.contains(&j.id) && !j.active()) {
                if !in_front {
                    let _ = app
                        .notification()
                        .builder()
                        .title(job.project.clone().unwrap_or_else(|| "Actuator".into()))
                        .body(ended_sentence(job))
                        .show();
                }
            }
        }
        active = Some(now);
        *state.jobs.lock().unwrap() = jobs;
        update_context_menu(&app);
        send_opened_files(&app);
    }
}

// ------------------------------------------------------------------ the app

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            show_main_window(app);
            open_files(app, files_in(argv.into_iter().skip(1)));
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_notification::init())
        .invoke_handler(tauri::generate_handler![
            get_server_info,
            restart_backend,
            get_diagnostics,
            reveal_path,
            set_run_in_front,
            check_for_update
        ])
        .on_page_load(|webview, payload| {
            if payload.event() == tauri::webview::PageLoadEvent::Started {
                if let Some(state) = webview.try_state::<AppState>() {
                    state.page_ready.store(false, Ordering::SeqCst);
                }
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();
            let data_dir: PathBuf = app.path().app_data_dir()?;
            let (menu, context_menu) = build_menu(&handle)?;
            app.set_menu(menu)?;
            let tray = build_tray(&handle);
            app.manage(AppState {
                backend: BackendManager::new(data_dir),
                quitting: AtomicBool::new(false),
                asking: AtomicBool::new(false),
                in_front: Mutex::new(InFront::default()),
                jobs: Mutex::new(Vec::new()),
                context_menu,
                page_ready: AtomicBool::new(false),
                opened: Mutex::new(
                    files_in(std::env::args().skip(1))
                        .into_iter()
                        .chain(std::mem::take(&mut *OPENED_BEFORE_SETUP.lock().unwrap()))
                        .collect(),
                ),
                tray,
            });
            update_context_menu(&handle);
            create_window(&handle)?;
            // Every menu's events come here, the tray's too.
            app.on_menu_event(|app, event| match event.id().as_ref() {
                "quit" | "tray.quit" => request_quit(app),
                "tray.show" => show_main_window(app),
                "tray.status" => {}
                id => {
                    show_main_window(app);
                    emit_page(app, "actuator:menu", &serde_json::json!({ "id": id }), None);
                }
            });
            app.state::<AppState>().backend.start_async(handle.clone());
            std::thread::spawn(move || watch(handle));
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                if app.state::<AppState>().quitting.load(Ordering::SeqCst) {
                    return;
                }
                api.prevent_close();
                if cfg!(target_os = "macos") {
                    // The run goes on; the Dock, or the menu-bar item's Show, brings the window back.
                    let _ = window.hide();
                } else {
                    request_close(app);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building the Actuator desktop app");

    let quitting = |app: &AppHandle| app.try_state::<AppState>().is_none_or(|s| s.quitting.load(Ordering::SeqCst));
    app.run(move |app, event| match event {
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { has_visible_windows: false, .. } => {
            if !quitting(app) {
                show_main_window(app);
            }
        }
        #[cfg(target_os = "macos")]
        RunEvent::Opened { urls } => {
            open_files(app, urls.iter().filter_map(|u| u.to_file_path().ok()).map(|p| p.display().to_string()).collect());
        }
        RunEvent::ExitRequested { api, .. } => {
            if !quitting(app) {
                api.prevent_exit();
                request_quit(app);
            }
        }
        RunEvent::Exit if app.try_state::<AppState>().is_some() => exit_without_asking(app),
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn navigation_never_leaves_the_app_page() {
        let dev = Url::parse("http://127.0.0.1:5173/").unwrap();
        for ok in ["tauri://localhost/index.html", "http://tauri.localhost/", "http://127.0.0.1:5173/x"] {
            assert!(is_app_url(&Url::parse(ok).unwrap(), Some(&dev)), "{ok}");
        }
        for bad in ["file:///tmp/data.jsonl", "https://huggingface.co/", "http://127.0.0.1:9999/"] {
            assert!(!is_app_url(&Url::parse(bad).unwrap(), Some(&dev)), "{bad}");
        }
    }

    #[test]
    fn the_dock_shows_only_a_measured_fraction() {
        let job = |status: &str, fraction| Job {
            id: "1".into(),
            kind: "train".into(),
            status: status.into(),
            project: None,
            ended: None,
            fraction,
            resumable: false,
        };
        assert_eq!(dock_progress(&[job("running", Some(0.426))]), Some(43));
        assert_eq!(dock_progress(&[job("running", None)]), None);
        assert_eq!(dock_progress(&[job("finished", Some(1.0))]), None);
    }

    #[test]
    fn semver_comparison_handles_multi_digit_prefixes_and_prereleases() {
        assert!(is_newer_version("0.2.5", "0.2.10"));
        assert!(is_newer_version("0.2.5", "v0.2.10"));
        assert!(is_newer_version("0.2.5", &"v0.3.0".to_ascii_uppercase()));
        assert!(is_newer_version("0.2.5", "1.0.0"));
        assert!(is_newer_version("0.2.5-rc.1", "0.2.5"));
        assert!(is_newer_version("0.2.5-alpha.2", "0.2.5-alpha.10"));
        assert!(is_newer_version("0.2.5-1", "0.2.5-alpha"));
        assert!(is_newer_version("0.2.5", "0.2.5.1"));

        assert!(!is_newer_version("0.2.5", "v0.2.5"));
        assert!(!is_newer_version("0.2.5", "0.2.4"));
        assert!(!is_newer_version("0.2.10", "0.2.5"));
        assert!(!is_newer_version("0.2.5", "0.2.5-rc.1"));
        assert!(!is_newer_version("0.2.5+build.1", "0.2.5+build.2"));
        assert!(!is_newer_version("0.2", "0.2.0"));
        assert!(!is_newer_version("0.2.5", "vv0.2.6"));
        assert!(!is_newer_version("0.2.5", "nightly"));
        assert!(!is_newer_version("0.2.5", ""));
    }

    #[test]
    fn parse_release_json_extracts_version_url_and_rejects_bad_inputs() {
        let newer = parse_release_json(
            "0.2.5",
            r#"{"tag_name":"v0.2.10","html_url":"https://github.com/IluvatarLabs/actuator/releases/tag/v0.2.10"}"#,
        );
        assert_eq!(
            newer,
            UpdateCheck {
                current: "0.2.5".into(),
                latest: Some("0.2.10".into()),
                update_available: true,
                url: Some("https://github.com/IluvatarLabs/actuator/releases/tag/v0.2.10".into()),
                error: None,
            }
        );

        let same = parse_release_json("0.2.5", r#"{"tag_name":"v0.2.5","html_url":"javascript:alert(1)"}"#);
        assert!(!same.update_available);
        assert_eq!(same.latest.as_deref(), Some("0.2.5"));
        assert_eq!(same.url.as_deref(), Some("https://github.com/IluvatarLabs/actuator/releases/tag/v0.2.5"));
        assert!(same.error.is_none());

        let invalid_json = parse_release_json("0.2.5", "not json");
        assert!(!invalid_json.update_available);
        assert!(invalid_json.latest.is_none());
        assert!(invalid_json.error.is_some());

        let non_version = parse_release_json("0.2.5", r#"{"tag_name":"nightly"}"#);
        assert!(!non_version.update_available);
        assert!(non_version.latest.is_none());
        assert!(non_version.error.is_some());
    }
}
