// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! The Python environment the server runs in.
//!
//! Everything lives in the app's own data folder, which every function here takes as an
//! argument, so the whole path runs against any folder: `env/` (the environment), `python/`
//! (the Python uv downloads for it), `uv/` (uv itself, when the machine has none) and
//! `install.log`. Nothing has to be on the machine first: when no usable `uv` is found, a pinned
//! uv release is downloaded and its checksum checked against the `.sha256` files astral publishes
//! with that release. uv then installs its own
//! managed Python, so no Python on the machine is probed or used: on a Mac without the developer
//! tools, running `/usr/bin/python3` opens Apple's install dialog.
//!
//! At every launch the installed backend's version is compared with the app's; a different version
//! is installed over it in place, which keeps the add-ons installed beside it. When that update
//! cannot finish and the installed version is one the app's screens can drive ([`drivable`]), the
//! app runs it and says, in one sentence, that the update is waiting. An environment is deleted
//! only when it cannot run Python at all and the person chose Try Again after the failure.
//!
//! A failed step says what went wrong as far as it can be told from the step's own output: no
//! internet, this version not published (or the download refused), a full disk, or else the
//! step's last line.

use crate::logs;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
/// The oldest server this app's screens can drive. The page is built into the app and asks its
/// server for what a server of the app's version answers: 0.4.0's screens depend on the 0.4.0
/// server contract (including `/v0/pipeline/blocks` with the expanded pipeline block catalog,
/// `/v0/corpus/*`, and `vllm_mode: sequential`), which older servers do not answer. Raise it to
/// the app's version whenever the page starts to ask for something an older server does not
/// answer.
pub const OLDEST_SERVER: &str = "0.4.0";
const PYTHON_VERSION: &str = "3.12";
const UV_VERSION: &str = "0.13.5";
/// The oldest uv found on the machine that is used instead of the pinned one: every flag passed
/// below exists in it.
const UV_FLOOR: (u32, u32) = (0, 5);
/// How much of a failed step's output is kept to tell what went wrong.
const OUTPUT_KEPT: usize = 40;
/// How long a download may take: curl's `--max-time` for one try, and wget's whole download,
/// which wget itself cannot bound.
const DOWNLOAD_LIMIT: Duration = Duration::from_secs(900);
/// The detail of a command ended because it ran past its limit ([`run_within`]).
const TIMED_OUT: &str = "it was still going after 15 minutes";

/// What the install tells the window: a phase starting, or one line of a command's output.
pub enum Report<'a> {
    Phase(&'static str, String),
    Line(&'a str),
}

/// The pid of the install command running now, so quitting can stop it instead of leaving it to
/// change the environment after the app is gone.
pub type RunningInstall = Arc<Mutex<Option<u32>>>;

pub struct Env {
    pub python: PathBuf,
    /// The uv that installed (or would install) into it, put on the server's PATH so the server's
    /// add-on installs use it (`actuator/server/addons.py` looks for `uv` on PATH).
    pub uv: Option<PathBuf>,
    /// Set when the update to the app's version could not finish and the version already
    /// installed, which the screens can drive, runs until it does: the one sentence that says so.
    pub waiting: Option<String>,
}

/// One plain sentence for the window saying what failed and what to do.
pub type InstallError = String;

fn clean_ld_library_path(ld: &OsStr, appdir: &Path) -> Option<std::ffi::OsString> {
    let kept: Vec<PathBuf> = std::env::split_paths(ld)
        .filter(|p| !p.as_os_str().is_empty() && !p.starts_with(appdir))
        .collect();
    if kept.is_empty() {
        None
    } else {
        std::env::join_paths(kept).ok()
    }
}

fn sanitize_appimage_env(
    cmd: &mut Command,
    appimage: Option<&OsStr>,
    appdir: Option<&OsStr>,
    ld_library_path: Option<&OsStr>,
) {
    if !appimage.is_some_and(|v| !v.is_empty()) {
        return;
    }
    cmd.env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONDONTWRITEBYTECODE");
    if let (Some(appdir), Some(ld)) = (appdir.filter(|v| !v.is_empty()), ld_library_path) {
        match clean_ld_library_path(ld, Path::new(appdir)) {
            Some(cleaned) => {
                cmd.env("LD_LIBRARY_PATH", cleaned);
            }
            None => {
                cmd.env_remove("LD_LIBRARY_PATH");
            }
        }
    }
}

pub fn command(program: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    sanitize_appimage_env(
        &mut cmd,
        std::env::var_os("APPIMAGE").as_deref(),
        std::env::var_os("APPDIR").as_deref(),
        std::env::var_os("LD_LIBRARY_PATH").as_deref(),
    );
    cmd
}

/// The PyPI release of the app's own version; `ACTUATOR_INSTALL_SPEC` names another source
/// (such as `--find-links /path/to/dist actuator-train[app,documents]==0.2.3` or a local checkout
/// pair) for builds whose release is not published yet.
pub fn install_spec() -> String {
    if let Ok(explicit) = std::env::var("ACTUATOR_INSTALL_SPEC") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    format!("actuator-train[app,documents]=={APP_VERSION}")
}

/// Splits an install spec into `uv pip install` arguments while preserving quoted paths
/// (with spaces) and keeping unquoted PEP 508 `pkg @ url` specs as a single argument.
fn parse_install_args(spec: &str) -> Vec<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if Path::new(trimmed).exists() {
        return vec![trimmed.to_string()];
    }
    let mut raw = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in trimmed.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => current.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !current.is_empty() {
                    raw.push(std::mem::take(&mut current));
                }
            }
            None => current.push(ch),
        }
    }
    if !current.is_empty() {
        raw.push(current);
    }
    let mut args: Vec<String> = Vec::with_capacity(raw.len());
    let mut iter = raw.into_iter().peekable();
    while let Some(tok) = iter.next() {
        if tok == "@" {
            if let (Some(prev), Some(next)) = (args.last_mut(), iter.next()) {
                prev.push_str(" @ ");
                prev.push_str(&next);
                continue;
            }
        }
        args.push(tok);
    }
    args
}

/// Whether this app's screens can drive a server that reports `server` as its version.
pub fn drivable(server: Option<&str>) -> bool {
    drivable_by(server, APP_VERSION)
}

/// From [`OLDEST_SERVER`] up to the app's own version: a newer server may have changed what it
/// answers. A version that is not plain numbers (a pre-release, a local build) only by an app of
/// exactly that version.
fn drivable_by(server: Option<&str>, app: &str) -> bool {
    let Some(server) = server else {
        return false;
    };
    if server == app {
        return true;
    }
    let numbers = |v: &str| v.split('.').map(|part| part.parse::<u32>().ok()).collect::<Option<Vec<u32>>>();
    match (numbers(server), numbers(OLDEST_SERVER), numbers(app)) {
        (Some(server), Some(oldest), Some(app)) => oldest <= server && server <= app,
        _ => false,
    }
}

pub fn env_python_path(env_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        env_dir.join("Scripts").join("python.exe")
    } else {
        env_dir.join("bin").join("python")
    }
}

enum Probe {
    /// The server imports and reports this version; `missing` names what the app installs with it
    /// that is not there (empty when nothing is).
    Ready { version: String, missing: Vec<String> },
    /// Python runs (3.11 or newer) but the backend is missing or its server does not import.
    NeedsInstall,
    /// No Python runs here, or one older than 3.11.
    Unusable,
}

/// The server imports and, when `actuator-studio` is installed, its version matches
/// `actuator-train` (if `actuator-studio` is absent while `actuator.server.api` still imports,
/// as in an environment created before the two-package split, `actuator-studio` is reported in
/// `missing` so online launches upgrade cleanly while offline launches keep the drivable server
/// running). Then every distribution the app installs with it is looked for: what
/// `actuator-train[app,documents]` names, read from the installed package's own requirements,
/// what `actuator-studio` requires unconditionally (`fastapi`, `uvicorn[standard]`,
/// `python-multipart`), and what those name for the extras they were asked for
/// (`markitdown[docx,pdf]`). Prints the version, then the names not found. A requirement that
/// holds only on some systems is passed over: that needs a marker evaluator the environment may
/// not have.
const PROBE: &str = r#"import sys
if sys.version_info < (3, 11): raise SystemExit(3)
import importlib.metadata as m, re
v = m.version('actuator-train')
import actuator.server.api
seen, missing = set(), []
try:
    sv = m.version('actuator-studio')
except m.PackageNotFoundError:
    sv = None
    missing.append('actuator-studio')
else:
    if sv != v:
        raise SystemExit(1)
def need(dist, extras, base=False):
    for line in m.requires(dist) or []:
        req, _, marker = line.partition(';')
        if marker.strip():
            only = re.fullmatch(r"\s*extra\s*==\s*['\"]([^'\"]+)['\"]\s*", marker)
            if not only or only.group(1) not in extras:
                continue
        elif not base:
            continue
        name, wanted = re.match(r"\s*([A-Za-z0-9._-]+)\s*(?:\[([^\]]*)\])?", req).groups()
        key = (name.lower(), wanted)
        if key in seen:
            continue
        seen.add(key)
        try:
            m.version(name)
        except m.PackageNotFoundError:
            if name.lower() not in {x.lower() for x in missing}:
                missing.append(name)
            continue
        need(name, {e.strip() for e in (wanted or '').split(',') if e.strip()})
need('actuator-train', {'app', 'documents'})
if sv is not None:
    need('actuator-studio', set(), base=True)
print(v)
print(' '.join(missing))
"#;

fn probe(python: &Path, log: Option<&mut std::fs::File>) -> Probe {
    if !python.is_file() {
        if let Some(log) = log {
            let _ = writeln!(log, "start check: {} not found", python.display());
        }
        return Probe::Unusable;
    }
    match command(python)
        .args(["-c", PROBE])
        .stdin(Stdio::null())
        .output()
    {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut lines = text.lines();
            let version = lines.next().unwrap_or_default().trim().to_string();
            let missing = lines.next().unwrap_or_default().split_whitespace().map(str::to_string).collect();
            Probe::Ready { version, missing }
        }
        Ok(out) => {
            if let Some(log) = log {
                let _ = writeln!(log, "start check failed ({}):", out.status);
                let stderr = String::from_utf8_lossy(&out.stderr);
                if !stderr.trim().is_empty() {
                    let _ = writeln!(log, "{}", stderr.trim_end());
                }
            }
            if out.status.code() == Some(3) || out.status.code().is_none() {
                Probe::Unusable
            } else {
                Probe::NeedsInstall
            }
        }
        Err(e) => {
            if let Some(log) = log {
                let _ = writeln!(log, "start check could not run {}: {e}", python.display());
            }
            Probe::Unusable
        }
    }
}

/// Makes the environment in `data_dir` ready for this version of the app and returns its Python.
/// `try_again` is true only when the person chose Try Again after a failed install.
pub fn ensure_env(
    data_dir: &Path,
    try_again: bool,
    running: &RunningInstall,
    report: &dyn Fn(Report),
) -> Result<Env, InstallError> {
    ensure_env_for(data_dir, try_again, running, report, APP_VERSION)
}

fn ensure_env_for(
    data_dir: &Path,
    try_again: bool,
    running: &RunningInstall,
    report: &dyn Fn(Report),
    app: &str,
) -> Result<Env, InstallError> {
    let env_dir = data_dir.join("env");
    let python = env_python_path(&env_dir);
    // The version installed now, when the update cannot finish: kept running if the screens can
    // drive it, else named in the sentence.
    let mut installed: Option<String> = None;
    let fresh = match probe(&python, None) {
        Probe::Ready { version, missing } if version == app && missing.is_empty() => {
            return Ok(Env { python, uv: usable_uv(data_dir), waiting: None });
        }
        Probe::Ready { version, missing } if version == app => {
            report(Report::Phase("installing", format!("Installing what Actuator is missing ({})…", missing.join(", "))));
            installed = Some(version);
            false
        }
        Probe::Ready { version, .. } => {
            report(Report::Phase("updating", format!("Updating Actuator from {version} to {app}…")));
            installed = Some(version);
            false
        }
        Probe::NeedsInstall => {
            report(Report::Phase("installing", "Installing Actuator…".into()));
            false
        }
        Probe::Unusable if env_dir.exists() && !try_again => {
            return Err("Actuator's Python environment no longer works. Try Again sets it up \
                        again; add-ons installed in it will need installing again."
                .into());
        }
        Probe::Unusable => true,
    };

    std::fs::create_dir_all(data_dir).map_err(|e| io_sentence("create its folder", &e))?;
    let mut log = logs::create_private(&data_dir.join("install.log"))
        .map_err(|e| io_sentence("write its install log", &e))?;
    let _ = writeln!(log, "Actuator {app}: setting up {}", env_dir.display());

    match install_into(data_dir, &env_dir, &python, fresh, &mut log, running, report) {
        Ok(uv) => match probe(&python, Some(&mut log)) {
            Probe::Ready { version, missing } if version == app && missing.is_empty() => {
                Ok(Env { python, uv: Some(uv), waiting: None })
            }
            // Installed, and still not all there: taken as it is, it would be installed again at
            // every launch.
            Probe::Ready { version, missing } if version == app => {
                let _ = writeln!(log, "installed, and still missing: {}", missing.join(", "));
                Err(format!(
                    "Actuator was installed, but {} did not install with it. Copy Diagnostics shows why.",
                    missing.join(", ")
                ))
            }
            Probe::Ready { version, .. } => {
                let _ = writeln!(log, "installed {version}, not {app}, from {}", install_spec());
                Err(format!(
                    "Actuator {app} needs its own version of its server, but the install gave \
                     version {version}, so it was not started. Copy Diagnostics shows where the \
                     install came from."
                ))
            }
            _ => Err(String::from("Actuator was installed but does not start. Copy Diagnostics shows why.")),
        },
        Err(Failed::Stopped) => Err("Actuator was quit while it was installing.".into()),
        Err(failed) => {
            let _ = writeln!(log, "stopped: {}", failed.sentence(None, app));
            let keep = installed.as_deref().filter(|v| drivable_by(Some(v), app));
            if let Some(version) = keep {
                // The failed step may have changed the environment: it is run only if its server
                // still imports and reports the version it had.
                if matches!(probe(&python, Some(&mut log)), Probe::Ready { version: now, .. } if now == version) {
                    let _ = writeln!(log, "running the installed {version} until the update can finish");
                    return Ok(Env {
                        python,
                        uv: usable_uv(data_dir),
                        waiting: Some(failed.waiting(version, app)),
                    });
                }
            }
            Err(failed.sentence(installed.as_deref().filter(|v| *v != app), app))
        }
    }
}

/// uv (found or fetched), then a new environment when `fresh`, then the backend into it.
fn install_into(
    data_dir: &Path,
    env_dir: &Path,
    python: &Path,
    fresh: bool,
    log: &mut std::fs::File,
    running: &RunningInstall,
    report: &dyn Fn(Report),
) -> Result<PathBuf, Failed> {
    let uv = match usable_uv(data_dir) {
        Some(uv) => uv,
        None => fetch_uv(data_dir, log, running, report)?,
    };
    let _ = writeln!(log, "uv: {}", uv.display());

    if fresh {
        if env_dir.exists() {
            // Reached only on Try Again after a failure, with an environment that cannot run Python.
            std::fs::remove_dir_all(env_dir)
                .map_err(|e| Failed::Said(io_sentence("remove its old environment", &e)))?;
        }
        report(Report::Phase("python", "Setting up Python…".into()));
        let mut venv = uv_command(&uv, data_dir);
        venv.args(["venv", "--seed", "--python", PYTHON_VERSION, "--python-preference", "only-managed"])
            .arg(env_dir);
        run_streaming(venv, log, running, report).map_err(|e| e.failed(Step::Python))?;
        report(Report::Phase("installing", "Installing Actuator…".into()));
    } else {
        // A distribution named `actuator` (the backend's name in 0.2.0) owns the same import
        // package as `actuator-train`, so it is removed first: removed after, it would take files
        // the two share. It is usually not there. Stopped, it stops the install as every step
        // does; any other failure only goes to the log.
        let mut old = uv_command(&uv, data_dir);
        old.args(["pip", "uninstall", "--python"]).arg(python).arg("actuator");
        match run_streaming(old, log, running, &|_| {}) {
            Ok(()) => {}
            Err(e) if e.stopped => return Err(Failed::Stopped),
            Err(e) => {
                let _ = writeln!(log, "could not remove `actuator` ({}); installing anyway", e.detail);
            }
        }
    }

    // Both packages' files are written even when this version is already recorded: removing
    // `actuator` above takes the files it shared with `actuator-train` and `actuator-studio`.
    let mut install = uv_command(&uv, data_dir);
    install
        .args(["pip", "install", "--python"])
        .arg(python)
        .args([
            "--reinstall-package",
            "actuator-train",
            "--reinstall-package",
            "actuator-studio",
        ])
        .args(parse_install_args(&install_spec()));
    run_streaming(install, log, running, report).map_err(|e| e.failed(Step::Actuator))?;
    Ok(uv)
}

/// The step of the install that failed.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    Installer,
    Python,
    Actuator,
}

/// What a failed step's output says went wrong.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Cause {
    Offline,
    /// Not there, or not allowed: a version not published yet answers 404.
    Refused,
    DiskFull,
    Other,
}

#[derive(Debug)]
enum Failed {
    Step { step: Step, cause: Cause, last: String },
    /// Quit stopped it.
    Stopped,
    /// A sentence of its own.
    Said(String),
}

impl Failed {
    /// The sentence the window shows. `updating_from`: the version installed before, which the
    /// screens cannot drive (else the app would be running it).
    fn sentence(&self, updating_from: Option<&str>, app: &str) -> String {
        let (step, cause, last) = match self {
            Failed::Step { step, cause, last } => (*step, *cause, last.as_str()),
            Failed::Stopped => return "Actuator was quit while it was installing.".into(),
            Failed::Said(sentence) => return sentence.clone(),
        };
        let thing = match step {
            Step::Installer => format!("its installer (uv {UV_VERSION})"),
            Step::Python => format!("Python {PYTHON_VERSION}"),
            Step::Actuator => format!("Actuator {app}"),
        };
        match cause {
            Cause::Offline if updating_from.is_some() => format!(
                "Actuator was updated to {app}. This version needs the internet once to finish \
                 updating. Connect, then choose Try Again."
            ),
            Cause::Offline => format!(
                "Actuator could not reach the internet to download {thing}. Check the internet \
                 connection, then choose Try Again."
            ),
            Cause::Refused if step == Step::Actuator => format!(
                "Actuator {app} could not be downloaded: this version is not published yet, or the \
                 download was refused. Choose Try Again later, or install a published version of \
                 the app."
            ),
            Cause::Refused => format!(
                "The download of {thing} was refused, so Actuator could not set itself up. Choose \
                 Try Again later."
            ),
            Cause::DiskFull => disk_full_sentence(),
            Cause::Other => {
                let doing = match step {
                    Step::Installer => "Downloading the installer",
                    Step::Python => "Setting up Python",
                    Step::Actuator => "Installing Actuator",
                };
                format!("{doing} failed: {last}. Choose Try Again; Copy Diagnostics copies the whole log.")
            }
        }
    }

    /// The one sentence shown while `version` runs because the update to `app` did not finish.
    fn waiting(&self, version: &str, app: &str) -> String {
        let why = match self {
            Failed::Step { cause: Cause::Offline, .. } => "it needs an internet connection".to_string(),
            Failed::Step { cause: Cause::Refused, .. } => {
                "this version is not published yet, or its download was refused".to_string()
            }
            Failed::Step { cause: Cause::DiskFull, .. } => "there is not enough free disk space".to_string(),
            Failed::Step { last, .. } => last.clone(),
            Failed::Said(sentence) => sentence.trim_end_matches('.').to_string(),
            Failed::Stopped => "it was stopped".to_string(),
        };
        if version == app {
            format!("Part of what Actuator installs is missing and could not be installed: {why}.")
        } else {
            format!("Actuator runs {version} until the update to {app} can finish: {why}.")
        }
    }
}

fn disk_full_sentence() -> String {
    "There is not enough free disk space to install Actuator. Free some space, then choose Try Again."
        .into()
}

/// "Actuator could not <what>: <error>", or the full-disk sentence when that is the error.
fn io_sentence(what: &str, e: &std::io::Error) -> String {
    // ERROR_DISK_FULL and ERROR_HANDLE_DISK_FULL; ENOSPC and EDQUOT.
    let full: &[i32] = if cfg!(windows) {
        &[112, 39]
    } else if cfg!(target_os = "linux") {
        &[28, 122]
    } else {
        &[28, 69]
    };
    if e.raw_os_error().is_some_and(|code| full.contains(&code)) {
        disk_full_sentence()
    } else {
        format!("Actuator could not {what}: {e}")
    }
}

/// What a step's output says went wrong. uv draws its error chain with box characters and wraps
/// it, so the lines are joined and the drawing removed first.
fn cause_of(output: &[String]) -> Cause {
    let joined: String = output
        .join(" ")
        .chars()
        .map(|c| if "│├╰╭╮╯─▶×".contains(c) { ' ' } else { c })
        .collect();
    let text = joined.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let any = |needles: &[&str]| needles.iter().any(|n| text.contains(n));
    if any(&[
        "no space left on device",
        "(os error 28)",
        "not enough space on the disk",
        "(os error 112)",
        "disk quota exceeded",
    ]) {
        Cause::DiskFull
    } else if any(&[
        "404 not found",
        "403 forbidden",
        "401 unauthorized",
        "410 gone",
        "returned error: 404",
        "returned error: 403",
        "returned error: 401",
        "returned error: 410",
        "there is no version of actuator-train",
        "there is no version of actuator-studio",
        "actuator-train was not found in the package registry",
        "actuator-studio was not found in the package registry",
    ]) {
        Cause::Refused
    } else if any(&[
        "dns error",
        "failed to lookup address",
        "could not resolve host",
        "temporary failure in name resolution",
        "client error (connect)",
        "tcp connect error",
        "connection refused",
        "network is unreachable",
        "no route to host",
        "timed out",
        "operation too slow",
        "error sending request",
        "failed to connect to",
        "connection reset",
    ]) {
        Cause::Offline
    } else {
        Cause::Other
    }
}

/// The last line of the output with uv's drawing removed, cut to a readable length.
fn last_line(output: &[String], detail: &str) -> String {
    let line = output
        .iter()
        .rev()
        .map(|l| l.trim_start_matches(|c: char| "│├╰╭╮╯─▶× ".contains(c)).trim())
        .find(|l| !l.is_empty())
        .unwrap_or(detail);
    let line = line.trim_start_matches("error: ").trim_end_matches('.');
    match line.char_indices().nth(200) {
        Some((cut, _)) => format!("{}…", &line[..cut]),
        None => line.to_string(),
    }
}

fn uv_command(uv: &Path, data_dir: &Path) -> Command {
    let mut cmd = command(uv);
    cmd.env("UV_PYTHON_INSTALL_DIR", data_dir.join("python"))
        .env("NO_COLOR", "1")
        .env("UV_NO_PROGRESS", "1");
    cmd
}

/// A command that did not end well.
struct RunError {
    /// A quit stopped it, or a signal ended it.
    stopped: bool,
    /// It could not be started at all (not on this computer).
    not_started: bool,
    detail: String,
    /// The end of what it printed.
    output: Vec<String>,
}

impl RunError {
    fn failed(self, step: Step) -> Failed {
        if self.stopped {
            return Failed::Stopped;
        }
        Failed::Step { step, cause: cause_of(&self.output), last: last_line(&self.output, &self.detail) }
    }
}

/// Runs `cmd`, writing every line it prints to `log` and to the window as it comes. Its pid is in
/// `running` while it runs, so a quit stops it.
fn run_streaming(
    cmd: Command,
    log: &mut std::fs::File,
    running: &RunningInstall,
    report: &dyn Fn(Report),
) -> Result<(), RunError> {
    run_within(cmd, log, running, report, None)
}

/// [`run_streaming`], and with a `limit`, the command is ended once it has run that long; it then
/// fails with [`TIMED_OUT`] as its detail.
fn run_within(
    mut cmd: Command,
    log: &mut std::fs::File,
    running: &RunningInstall,
    report: &dyn Fn(Report),
    limit: Option<Duration>,
) -> Result<(), RunError> {
    let _ = writeln!(log, "$ {cmd:?}");
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| RunError {
            stopped: false,
            not_started: true,
            detail: format!("it did not start: {e}"),
            output: Vec::new(),
        })?;
    *running.lock().unwrap() = Some(child.id());
    let (tx, rx) = mpsc::channel::<String>();
    let readers: Vec<_> = [
        child.stdout.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child.stderr.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|stream| {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        })
    })
    .collect();
    drop(tx);
    let child = Arc::new(Mutex::new(child));
    let timed_out = Arc::new(AtomicBool::new(false));
    // Dropped when this function returns, which ends the watch below.
    let (_finished, finished) = mpsc::channel::<()>();
    if let Some(limit) = limit {
        let (child, timed_out) = (Arc::clone(&child), Arc::clone(&timed_out));
        std::thread::spawn(move || {
            if finished.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
                timed_out.store(true, Ordering::SeqCst);
                // `Child::kill` signals nothing once the process has been collected, so an id the
                // system has given to another program is never signalled.
                let _ = child.lock().unwrap().kill();
            }
        });
    }
    let mut output = VecDeque::with_capacity(OUTPUT_KEPT);
    for line in rx {
        let _ = writeln!(log, "{line}");
        report(Report::Line(&line));
        if output.len() == OUTPUT_KEPT {
            output.pop_front();
        }
        output.push_back(line);
    }
    for reader in readers {
        let _ = reader.join();
    }
    // Looked at, not waited for while holding the lock, so the watch can still end a command that
    // closed its output without ending.
    let status = loop {
        match child.lock().unwrap().try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => break Err(e),
        }
    };
    // A quit takes the pid out of `running` as it stops the command (`stop_starting`); on Windows
    // the stopped command still ends with an exit code, so this is how a stop is known there.
    let quit = running.lock().unwrap().take().is_none();
    let timed_out = timed_out.load(Ordering::SeqCst);
    let failed = |stopped: bool, detail: String| RunError {
        stopped,
        not_started: false,
        detail,
        output: output.iter().cloned().collect(),
    };
    match status {
        _ if quit => Err(failed(true, "it was stopped".into())),
        Ok(s) if s.success() => Ok(()),
        _ if timed_out => Err(failed(false, TIMED_OUT.into())),
        Err(e) => Err(failed(false, e.to_string())),
        Ok(s) => Err(match s.code() {
            Some(code) => failed(false, format!("it ended with code {code}")),
            None => failed(true, "it was stopped".into()),
        }),
    }
}

// ------------------------------------------------------------------ uv

fn uv_file_name() -> &'static str {
    if cfg!(windows) {
        "uv.exe"
    } else {
        "uv"
    }
}

/// GUI apps on macOS get launchd's bare PATH, so the usual install folders are checked as well
/// (`.docker/bin`: Docker Desktop's command-line tools when installed for this user only, which
/// agent tasks run their containers with).
pub fn extra_bin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = logs::home_dir() {
        let h = PathBuf::from(home);
        for rel in [".local/bin", ".cargo/bin", "anaconda3/bin", "miniconda3/bin", "miniforge3/bin", ".docker/bin"] {
            dirs.push(h.join(rel));
        }
    }
    if !cfg!(windows) {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    dirs
}

fn uv_version(uv: &Path) -> Option<(u32, u32)> {
    let out = command(uv)
        .arg("--version")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    parse_uv_version(&String::from_utf8_lossy(&out.stdout))
}

fn parse_uv_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.split_whitespace().nth(1)?.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// The uv to use: one downloaded here before, else one on the machine new enough for the flags
/// used here, else none (and [`fetch_uv`] downloads the pinned release).
pub fn usable_uv(data_dir: &Path) -> Option<PathBuf> {
    let ours = data_dir.join("uv").join(uv_file_name());
    if ours.is_file() && uv_version(&ours).is_some() {
        return Some(ours);
    }
    std::iter::once(PathBuf::from(uv_file_name()))
        .chain(extra_bin_dirs().into_iter().map(|d| d.join(uv_file_name())).filter(|p| p.is_file()))
        .find(|candidate| uv_version(candidate).is_some_and(|v| v >= UV_FLOOR))
}

/// The pinned uv archive for this machine and its SHA-256.
fn uv_asset() -> Option<(&'static str, &'static str)> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    Some(match (os, arch) {
        ("macos", "aarch64") => ("uv-aarch64-apple-darwin.tar.gz", "743f85035a1996ecb350659e01cd9faea9709829be09b1b4b03c73eaf3c9cd73"),
        ("macos", "x86_64") => ("uv-x86_64-apple-darwin.tar.gz", "b0f52b0e3945b4107d89024ea38e625683011fbfc05a0d98f9fa2d6dcee28c66"),
        ("linux", "x86_64") => ("uv-x86_64-unknown-linux-gnu.tar.gz", "f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f"),
        ("linux", "aarch64") => ("uv-aarch64-unknown-linux-gnu.tar.gz", "4bb69cf95ed13f23713bb7bc09f241896ea0c75b7c557e615a20604b82f9c403"),
        ("windows", "x86_64") => ("uv-x86_64-pc-windows-msvc.zip", "a38b8d1902b7cfbc76b423ba1bb456f623f42064cdc72628b6075b89afd1019a"),
        ("windows", "aarch64") => ("uv-aarch64-pc-windows-msvc.zip", "09f47edf90726084a70f9426f6e3ca4f46e9bf7cbf23b1716ec64d60b055fae3"),
        _ => return None,
    })
}

/// Downloads the pinned uv into `data_dir/uv/`, checks its checksum and unpacks it, with the
/// system's own `curl` (or `wget`) and `tar`, as uv's own installer does.
fn fetch_uv(
    data_dir: &Path,
    log: &mut std::fs::File,
    running: &RunningInstall,
    report: &dyn Fn(Report),
) -> Result<PathBuf, Failed> {
    let (asset, sha256) = uv_asset().ok_or_else(|| {
        Failed::Said(format!(
            "Actuator cannot set itself up on this kind of computer ({} {}).",
            std::env::consts::OS,
            std::env::consts::ARCH
        ))
    })?;
    report(Report::Phase("downloading", format!("Downloading the installer (uv {UV_VERSION})…")));
    let dir = data_dir.join("uv");
    let unpack = dir.join("unpack");
    let archive = dir.join(asset);
    let _ = std::fs::remove_dir_all(&unpack);
    std::fs::create_dir_all(&unpack).map_err(|e| Failed::Said(io_sentence("create its folder", &e)))?;
    let url = format!("https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{asset}");
    let _ = writeln!(log, "downloading {url}");
    let downloaded = download(&url, &archive, log, running, report);
    let cleanup = || {
        let _ = std::fs::remove_file(&archive);
        let _ = std::fs::remove_dir_all(&unpack);
    };
    if let Err(e) = downloaded {
        cleanup();
        return Err(e);
    }
    let actual = std::fs::read(&archive).map(|bytes| hex(&Sha256::digest(&bytes)));
    if actual.as_deref().ok() != Some(sha256) {
        let _ = writeln!(log, "checksum: expected {sha256}, got {actual:?}");
        cleanup();
        return Err(Failed::Said(String::from(
            "The installer that was downloaded is not the expected file, so it was not used. Try Again.",
        )));
    }
    let tar = command("tar")
        .arg(if asset.ends_with(".zip") { "-xf" } else { "-xzf" })
        .arg(&archive)
        .arg("-C")
        .arg(&unpack)
        .stdin(Stdio::null())
        .output();
    let found = match tar {
        Ok(out) if out.status.success() => find_file(&unpack, uv_file_name(), 2),
        Ok(out) => {
            let _ = log.write_all(&out.stderr);
            if cause_of(&[String::from_utf8_lossy(&out.stderr).into_owned()]) == Cause::DiskFull {
                cleanup();
                return Err(Failed::Step { step: Step::Installer, cause: Cause::DiskFull, last: String::new() });
            }
            None
        }
        Err(e) => {
            let _ = writeln!(log, "tar: {e}");
            None
        }
    };
    let target = dir.join(uv_file_name());
    let placed = found.map(|f| std::fs::rename(f, &target));
    cleanup();
    if !matches!(placed, Some(Ok(()))) {
        return Err(Failed::Said(String::from("The installer could not be unpacked. Try Again.")));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755));
    }
    Ok(target)
}

/// `curl`, else `wget` where there is no curl, each bounded: a connection that cannot be made in
/// 30 s ends a try, and so, for curl, does a download slower than 1 KiB/s for 30 s, or for wget no
/// data for 30 s (curl tries 4 times, so a stalled connection gives up after about two minutes).
/// No curl try runs past [`DOWNLOAD_LIMIT`], and wget, which has no such limit of its own, is
/// ended once its whole download has run that long. It runs as an install step does, so a quit
/// stops it.
fn download(
    url: &str,
    to: &Path,
    log: &mut std::fs::File,
    running: &RunningInstall,
    report: &dyn Fn(Report),
) -> Result<(), Failed> {
    let mut curl = command("curl");
    curl.args(["-fsSL", "--retry", "3", "--connect-timeout", "30", "--speed-limit", "1024"])
        .args(["--speed-time", "30", "--max-time"])
        .arg(DOWNLOAD_LIMIT.as_secs().to_string())
        .arg("-o")
        .arg(to)
        .arg(url);
    let error = match run_streaming(curl, log, running, report) {
        Ok(()) => return Ok(()),
        Err(e) if !e.not_started => return Err(e.failed(Step::Installer)),
        Err(e) => e,
    };
    let mut wget = command("wget");
    wget.args(["-q", "--timeout=30", "--tries=3", "-O"]).arg(to).arg(url);
    match run_within(wget, log, running, report, Some(DOWNLOAD_LIMIT)) {
        Ok(()) => Ok(()),
        Err(e) if e.not_started => Err(Failed::Said(format!(
            "Actuator needs curl or wget to download its installer, and this computer has neither ({}).",
            error.detail
        ))),
        Err(e) if e.stopped => Err(Failed::Stopped),
        // wget prints nothing when quiet; its exit code says what failed (4: the network, 8: the
        // server answered with an error). One ended at the limit reads as a connection too slow
        // to use, as curl's own time limit does ("timed out").
        Err(e) => {
            let cause = match e.detail.as_str() {
                "it ended with code 4" | TIMED_OUT => Cause::Offline,
                "it ended with code 8" => Cause::Refused,
                _ => cause_of(&e.output),
            };
            Err(Failed::Step { step: Step::Installer, cause, last: last_line(&e.output, &e.detail) })
        }
    }
}

fn find_file(dir: &Path, name: &str, depth: u32) -> Option<PathBuf> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.is_file() && path.file_name() == Some(OsStr::new(name)) {
            return Some(path);
        }
        if depth > 0 && path.is_dir() {
            if let Some(found) = find_file(&path, name, depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_spec_targets_the_pypi_release_of_this_version() {
        if std::env::var("ACTUATOR_INSTALL_SPEC").is_err() {
            assert_eq!(install_spec(), format!("actuator-train[app,documents]=={APP_VERSION}"));
        }
    }

    #[test]
    fn parse_install_args_handles_pypi_find_links_quotes_and_direct_urls() {
        assert_eq!(
            parse_install_args("actuator-train[app,documents]==0.2.3"),
            vec!["actuator-train[app,documents]==0.2.3"]
        );
        assert_eq!(
            parse_install_args("--find-links /tmp/dist actuator-train[app,documents]==0.2.3"),
            vec!["--find-links", "/tmp/dist", "actuator-train[app,documents]==0.2.3"]
        );
        assert_eq!(
            parse_install_args("--find-links '/tmp/my dist' '.[documents]' ./studio"),
            vec!["--find-links", "/tmp/my dist", ".[documents]", "./studio"]
        );
        assert_eq!(
            parse_install_args("actuator-train[app,documents] @ https://example.com/v0.2.3.tar.gz"),
            vec!["actuator-train[app,documents] @ https://example.com/v0.2.3.tar.gz"]
        );
    }

    #[test]
    fn env_python_path_matches_platform_layout() {
        let env_dir = Path::new("managed-env");
        let python = env_python_path(env_dir);
        #[cfg(windows)]
        assert_eq!(python, env_dir.join("Scripts").join("python.exe"));
        #[cfg(not(windows))]
        assert_eq!(python, env_dir.join("bin").join("python"));
    }

    #[test]
    fn this_machine_has_a_pinned_uv_and_old_uv_is_refused() {
        assert!(uv_asset().is_some());
        assert_eq!(parse_uv_version("uv 0.8.15 (8473ecba1)"), Some((0, 8)));
        assert!(parse_uv_version("uv 0.4.30").unwrap() < UV_FLOOR);
    }

    /// An environment that cannot run Python is never deleted at launch: only Try Again may.
    #[test]
    fn a_broken_environment_is_kept_until_try_again() {
        let dir = std::env::temp_dir().join(format!("actuator-env-test-{}", std::process::id()));
        let env_dir = dir.join("env");
        std::fs::create_dir_all(env_dir.join("lib")).unwrap();
        std::fs::write(env_dir.join("lib").join("addon.txt"), "kept").unwrap();
        let running = RunningInstall::default();
        assert!(ensure_env(&dir, false, &running, &|_| {}).is_err());
        assert!(env_dir.join("lib").join("addon.txt").is_file(), "the environment was deleted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The window names the cause it can tell from the step's own output (uv's and curl's words,
    /// as they print them), so a version that is not published never reads as a lost connection.
    #[test]
    fn a_failed_step_is_told_apart_by_its_output() {
        let lines = |text: &str| text.lines().map(str::to_string).collect::<Vec<_>>();
        let not_published = lines(
            "  × Failed to download and build `actuator-train @\n  ├─▶ Failed to fetch:\n  ╰─▶ HTTP status client \
             error (404 Not Found) for url\n      (https://codeload.github.com/x/tar.gz/refs/tags/v9.9.9)",
        );
        let not_published_pypi = lines(
            "  × No solution found when resolving dependencies:\n  ╰─▶ Because there is no version of \
             actuator-train[app]==9.9.9 and\n      you require actuator-train[app]==9.9.9",
        );
        let studio_missing_pypi = lines(
            "  × No solution found when resolving dependencies:\n  ╰─▶ Because actuator-studio was not \
             found in the package registry",
        );
        let offline = lines(
            "  ├─▶ Request failed after 3 retries\n  ├─▶ client error (Connect)\n  ├─▶ dns error\n  ╰─▶ failed to \
             lookup address information: nodename nor servname provided, or\n      not known",
        );
        let refused_port = lines("  ├─▶ tcp connect error\n  ╰─▶ Connection refused (os error 61)");
        let curl = lines("curl: (6) Could not resolve host: github.com");
        let full = lines("error: Failed to install: lib/foo.so\n  Caused by: No space left on device (os error 28)");
        let other = lines("  × No solution found when resolving dependencies:\n  ╰─▶ Because x was not found");
        assert_eq!(cause_of(&not_published), Cause::Refused);
        assert_eq!(cause_of(&not_published_pypi), Cause::Refused);
        assert_eq!(cause_of(&studio_missing_pypi), Cause::Refused);
        assert_eq!(cause_of(&offline), Cause::Offline);
        assert_eq!(cause_of(&refused_port), Cause::Offline);
        assert_eq!(cause_of(&curl), Cause::Offline);
        assert_eq!(cause_of(&full), Cause::DiskFull);
        assert_eq!(cause_of(&other), Cause::Other);
        assert_eq!(last_line(&other, "it ended with code 1"), "Because x was not found");
    }

    /// A command with a limit (wget's download, which has none of its own) is ended at the limit
    /// and fails as a stalled connection, not as a quit.
    #[cfg(unix)]
    #[test]
    fn a_download_that_does_not_end_is_ended_at_its_limit() {
        let dir = std::env::temp_dir().join(format!("actuator-limit-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut log = std::fs::File::create(dir.join("install.log")).unwrap();
        let mut cmd = Command::new("sleep");
        cmd.arg("60");
        let start = std::time::Instant::now();
        let failed = run_within(cmd, &mut log, &RunningInstall::default(), &|_| {}, Some(Duration::from_millis(300)))
            .expect_err("it ran past its limit");
        assert!(start.elapsed() < Duration::from_secs(5), "it was not ended at its limit");
        assert!(!failed.stopped, "read as a quit");
        assert_eq!(failed.detail, TIMED_OUT);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An updated app runs the environment it has only where its screens can drive that server.
    #[test]
    fn only_a_server_the_screens_can_drive_is_run() {
        assert!(drivable(Some(APP_VERSION)));
        assert!(drivable_by(Some(OLDEST_SERVER), "9.9.9"));
        assert!(drivable_by(Some("0.4.0"), "0.4.1"));
        assert!(!drivable_by(Some("0.3.7"), "0.4.0"));
        assert!(!drivable_by(Some("0.2.1"), "0.4.0"));
        assert!(!drivable_by(Some("0.4.1"), "0.4.0"), "a newer server");
        assert!(!drivable_by(Some("0.4.0rc1"), "0.4.1"));
        assert!(drivable_by(Some("0.4.0rc1"), "0.4.0rc1"));
        assert!(!drivable(None));
    }

    #[cfg(unix)]
    #[test]
    fn appimage_env_is_stripped_from_child_commands() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", r#"printf 'PH=%s|PP=%s|PB=%s|LD=%s' "$PYTHONHOME" "$PYTHONPATH" "$PYTHONDONTWRITEBYTECODE" "$LD_LIBRARY_PATH""#])
            .env("PYTHONHOME", "/tmp/.mount_Actuat/usr")
            .env("PYTHONPATH", "/tmp/.mount_Actuat/usr/lib/python")
            .env("PYTHONDONTWRITEBYTECODE", "1");
        sanitize_appimage_env(
            &mut cmd,
            Some(OsStr::new("/opt/Actuator.AppImage")),
            Some(OsStr::new("/tmp/.mount_Actuat")),
            Some(OsStr::new("/tmp/.mount_Actuat/usr/lib:/usr/local/cuda/lib64:/tmp/.mount_Actuat/lib")),
        );
        let out = cmd.output().expect("run sh");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "PH=|PP=|PB=|LD=/usr/local/cuda/lib64");

        let mut only_mount = Command::new("sh");
        only_mount.args(["-c", r#"printf 'LD=%s' "${LD_LIBRARY_PATH-<unset>}""#])
            .env("LD_LIBRARY_PATH", "/tmp/.mount_Actuat/usr/lib");
        sanitize_appimage_env(
            &mut only_mount,
            Some(OsStr::new("/opt/Actuator.AppImage")),
            Some(OsStr::new("/tmp/.mount_Actuat")),
            Some(OsStr::new("/tmp/.mount_Actuat/usr/lib")),
        );
        let out2 = only_mount.output().expect("run sh");
        assert_eq!(String::from_utf8_lossy(&out2.stdout), "LD=<unset>");
    }

    #[cfg(unix)]
    #[test]
    fn start_check_writes_stderr_to_install_log() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("actuator-probe-log-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake_py = dir.join("fake-python");
        std::fs::write(&fake_py, "#!/bin/sh\necho \"ModuleNotFoundError: No module named 'resource'\" >&2\nexit 1\n").unwrap();
        std::fs::set_permissions(&fake_py, std::fs::Permissions::from_mode(0o755)).unwrap();
        let log_path = dir.join("install.log");
        let mut log = std::fs::File::create(&log_path).unwrap();
        assert!(matches!(probe(&fake_py, Some(&mut log)), Probe::NeedsInstall));
        drop(log);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("ModuleNotFoundError: No module named 'resource'"), "log was: {logged}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
