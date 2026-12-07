// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! Keeping the computer awake while a run trains.
//!
//! A helper process holds the system's keep-awake for as long as the server on a job folder has a
//! job queued or running: this program, started with [`FLAG`]. It asks the server every few
//! seconds and ends by itself once the server says nothing is queued or running, or once the
//! server is gone. So the computer stays awake through a run the app has left (a Quit from the
//! Dock, a crash), and nothing is left behind when the run ends or the app does. One helper runs
//! per job folder, whichever launch started it: it holds a lock beside the app's data
//! (`keep-awake-<folder>.lock`), and a launch that finds the lock held starts none.
//!
//! - **macOS:** the helper runs `caffeinate -i -w <helper>`, which ends with the helper.
//! - **Linux:** the helper runs under `systemd-inhibit --what=idle`, which ends with it.
//! - **Windows:** the helper's own `SetThreadExecutionState`, which ends with it.

use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
#[cfg(not(windows))]
use std::process::Command;
use std::process::{Child, Stdio};
use std::time::Duration;

/// The argument that makes this program the helper: `--keep-awake <job folder> <lock file>`.
pub const FLAG: &str = "--keep-awake";
const CHECK: Duration = Duration::from_secs(5);

/// The helpers this launch started, collected once they end.
#[derive(Default)]
pub struct KeepAwake {
    helpers: Vec<Child>,
}

impl KeepAwake {
    /// Starts the helper for the server on `folder` unless one runs for it already.
    pub fn ensure(&mut self, data_dir: &Path, folder: &Path) {
        self.helpers.retain_mut(|child| matches!(child.try_wait(), Ok(None)));
        // The form the server is found by (`backend::answering`) and the lock is named by: a
        // server's record names its folder as Python resolves it, which on Windows is not Rust's.
        let Ok(folder) = std::fs::canonicalize(folder) else {
            return;
        };
        let folder = folder.as_path();
        let lock = lock_path(data_dir, folder);
        if crate::backend::lock_held(&lock) {
            return;
        }
        let _ = std::fs::create_dir_all(data_dir);
        if let Ok(child) = spawn(folder, &lock) {
            self.helpers.push(child);
        }
    }
}

fn lock_path(data_dir: &Path, folder: &Path) -> PathBuf {
    let digest = Sha256::digest(folder.as_os_str().as_encoded_bytes());
    let name: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
    data_dir.join(format!("keep-awake-{name}.lock"))
}

fn spawn(folder: &Path, lock: &Path) -> std::io::Result<Child> {
    let program = helper_program()?;
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut cmd = Command::new("systemd-inhibit");
        cmd.args(["--what=idle", "--who=Actuator", "--why=A model is training", "--mode=block"])
            .arg(program);
        cmd
    };
    #[cfg(not(target_os = "linux"))]
    let mut cmd = crate::install::command(program);
    cmd.arg(FLAG).arg(folder).arg(lock).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // Its own process group, so a signal to the app's group (Ctrl-C in a terminal) leaves it.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
}

/// This program. An AppImage runs from a mount that goes away when the app quits, so there the
/// helper starts the AppImage itself.
fn helper_program() -> std::io::Result<PathBuf> {
    #[cfg(target_os = "linux")]
    if let Some(image) = std::env::var_os("APPIMAGE").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(image));
    }
    std::env::current_exe()
}

/// The helper's whole life (`main` with [`FLAG`]): holds the keep-awake while the server on the
/// folder has a job queued or running. Its exit code: 0 when it ends as meant.
pub fn helper(args: &[OsString]) -> i32 {
    let [folder, lock] = args else {
        return 2;
    };
    // The server is found by its folder's canonical form (`backend::answering`); a folder not
    // found that way would be read as training for as long as anything holds its lock.
    let (Ok(folder), lock) = (std::fs::canonicalize(folder), Path::new(lock)) else {
        return 1;
    };
    let Ok(file) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(lock) else {
        return 1;
    };
    if file.try_lock().is_err() {
        // Another helper keeps the computer awake for this folder.
        return 0;
    }
    let _held = hold();
    while crate::backend::training(&folder) {
        std::thread::sleep(CHECK);
    }
    0
}

/// Takes the system's keep-awake for as long as this process runs.
#[cfg(target_os = "macos")]
fn hold() -> Option<Child> {
    Command::new("caffeinate")
        .args(["-i", "-w", &std::process::id().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

/// `systemd-inhibit` holds it around this process (`spawn`).
#[cfg(target_os = "linux")]
fn hold() -> Option<Child> {
    None
}

#[cfg(windows)]
fn hold() -> Option<Child> {
    use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
    // SAFETY: sets this thread's execution state, which the system drops when the thread ends.
    unsafe {
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    }
    None
}
