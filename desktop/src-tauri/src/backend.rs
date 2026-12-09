// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! The local `actuator serve` the window talks to.
//!
//! - **Coming back.** A server holds its job folder's lock (`.serve.lock`,
//!   `actuator/server/jobs.py`) for as long as its process lives, and the system lets go of it
//!   the moment the process ends, however it ends; it also writes its own record of itself (port,
//!   key, folder, process id) where only the person can read it (`actuator/server/cli.py`). So a
//!   launch whose job folder is not locked has no server to find, and starts one at once. One
//!   whose folder is locked takes over the server whose record names that folder and answers with
//!   its key, with any run it is training, whoever started it (an earlier launch, or a terminal).
//!   A server that holds the lock without answering (still starting, or stopping) is waited for
//!   until it answers or lets go. On Windows the servers of 0.2.0 and 0.2.1 held no lock, so there
//!   a server is also found by its record alone.
//! - **Which server.** Before starting a server, a launch looks at the folder the last server it
//!   used served (`server-folder` in the app's data), when that is not the folder it would use
//!   now (the projects folder was changed in Settings, or a missing drive came back): a server
//!   still running there is taken over too, so none it knows of is left running unseen. Taking
//!   over means: a server these screens can drive ([`install::drivable`]) is used when it is on
//!   the folder in use or has a run; an idle one is stopped; one these screens cannot drive (another
//!   version) with a run going is waited for, or stopped, as the person chooses.
//! - **Which process.** A server's process is known by its id and the time it started
//!   ([`Process`]), read while the server answers with its key; no process id alone is ever
//!   signalled. On Windows the environment's `python.exe` starts the interpreter as its child, so
//!   the server's id is the one in its own record, not the one this app started.
//! - **Stopping.** The server is asked to stop (SIGTERM; on Windows, where no signal reaches it,
//!   its runs are cancelled through the Job API first) and waited for within [`STOP_BOUND`], which
//!   covers stopping a run. Past that it is killed, with the processes it started (each job runs
//!   in a session of its own and would outlive it), and waited for again. Then any run still going
//!   in its folder is ended too: a run the server took over from a server that had stopped is not
//!   its child, and is found by its job's record (`process.json`), held before any signal to the
//!   server's own checks: the runner's id and start time, a command line naming the runner and
//!   that job's exit-code file, and on Linux the boot. One that cannot be confirmed is never
//!   signalled. A server or run that still runs, or may, is said to, in a sentence; nothing
//!   reports the server stopped until its process has ended, its folder is free and its runs have
//!   ended.
//! - Nothing shown in the window or copied by Copy Diagnostics carries a key (`logs::redact`).

use crate::install::{self, Report, RunningInstall};
use crate::logs;
use crate::power::KeepAwake;
use crate::process::{Process, Recorded};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};
use uuid::Uuid;

/// How long a quit waits for the server to stop before killing it. The server's own shutdown,
/// on SIGTERM, takes: up to 1 s for open requests (`timeout_graceful_shutdown=1`,
/// `actuator/server/api.py`), then, for a running job, up to 60 s for its training to end after
/// its stop signal (`STOP_GRACE`, `actuator/cli/launch.py`; `_stop`, `actuator/server/jobs.py`) and
/// two waits of up to 5 s for its worker (`EXIT_WAIT`, in `_stop` and `cancel`). The app's server
/// runs one job at a time (`--max-jobs` 1). With no run it stops in about a second, and the wait
/// ends when it does.
pub const STOP_BOUND: Duration = Duration::from_secs(90);
/// How long a run left after its server has stopped (one the server started, when the server had
/// to be killed; one it took over from a server that had stopped) gets to stop on SIGTERM before
/// SIGKILL: the grace the server itself gives a run it stops (`STOP_GRACE`,
/// `actuator/cli/launch.py`; `_stop`, `actuator/server/jobs.py`), in which a run on several
/// graphics cards stops the processes it started in sessions of their own. The wait ends as soon
/// as the runs have stopped.
#[cfg(unix)]
const JOB_GRACE: Duration = Duration::from_secs(60);
/// In each job's folder: the record of its process (`PROCESS_NAME`, `actuator/server/jobs.py`).
const JOB_PROCESS: &str = "process.json";
/// How long a killed process is given to be gone. SIGKILL cannot be refused; a process still there
/// after this is stuck in the system (a driver, a disk that does not answer).
const KILL_BOUND: Duration = Duration::from_secs(10);
const READY_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a launch waits for a server that holds the job folder but does not answer: one
/// starting answers within [`READY_TIMEOUT`], and one stopping (a quit cut short while it stopped
/// a run) lets go within [`STOP_BOUND`]. The lock does not say which it is, so the longer bounds
/// the wait; the wait ends as soon as the server answers or lets go.
const HOLD_BOUND: Duration = STOP_BOUND;
/// How often a launch looks at a run of another version it waits for.
const WAIT_POLL: Duration = Duration::from_secs(5);
/// The lock a server holds on its job folder (`LOCK_NAME`, `actuator/server/jobs.py`).
const LOCK: &str = ".serve.lock";
/// In the app's data folder: the job folder of the server this app last used.
const LAST_FOLDER: &str = "server-folder";
const TAIL_LINES: usize = 12;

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

/// One job as the server lists it (`GET /v0/jobs`).
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub project: Option<String>,
    /// How it ended (`ended`), once it has.
    pub ended: Option<String>,
    /// `progress.fraction`, while running and once the run has logged it.
    pub fraction: Option<f64>,
    /// `resumable`: `actuator resume` would resume the ended run now.
    pub resumable: bool,
}

impl Job {
    pub fn active(&self) -> bool {
        matches!(self.status.as_str(), "running" | "queued")
    }
}

pub fn counts(jobs: &[Job]) -> ActiveJobCounts {
    let mut counts = ActiveJobCounts::default();
    for job in jobs {
        match job.status.as_str() {
            "running" => counts.running += 1,
            "queued" => counts.queued += 1,
            _ => {}
        }
    }
    counts
}

/// `None` when the body is not a job list, so a bad reply is never read as "nothing running".
pub fn parse_jobs(body: &str) -> Option<Vec<Job>> {
    let parsed: serde_json::Value = serde_json::from_str(body).ok()?;
    let text = |job: &serde_json::Value, key: &str| job.get(key).and_then(|v| v.as_str()).map(str::to_string);
    parsed
        .get("jobs")?
        .as_array()?
        .iter()
        .map(|job| {
            Some(Job {
                id: text(job, "id")?,
                kind: text(job, "kind").unwrap_or_default(),
                status: text(job, "status")?,
                project: text(job, "project"),
                ended: text(job, "ended"),
                fraction: job.pointer("/progress/fraction").and_then(|v| v.as_f64()),
                resumable: job.get("resumable").and_then(|v| v.as_bool()).unwrap_or(false),
            })
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerInfo {
    pub base_url: String,
    pub token: String,
    pub port: u16,
    pub ready: bool,
    pub error: Option<String>,
}

/// The `actuator:bootstrap` event's payload.
#[derive(Debug, Clone, Serialize)]
pub struct Bootstrap {
    pub stage: String,
    pub message: String,
    pub error: Option<String>,
    pub log_tail: Option<String>,
}

/// A server's record of itself, as `actuator serve` writes it (`serve-<pid>.json` in
/// [`runtime_dir`]); the fields the shell reads.
#[derive(Debug, Clone, Deserialize)]
struct Record {
    /// The server's own process id (`os.getpid()`).
    pid: u32,
    port: u16,
    token: String,
    /// Its job folder.
    root: PathBuf,
}

/// A server found on a folder: its record, its answer's `actuator` version, and its process.
struct Found {
    record: Record,
    version: Option<String>,
    process: Option<Process>,
}

struct Server {
    record: Record,
    /// The server's own process; `None` where its start time could not be read, and then it is
    /// never signalled.
    process: Option<Process>,
    /// The process this launch started: the server itself, or on Windows the environment's
    /// `python.exe`, whose child is the server. `None` when taken over from another launch.
    child: Option<Child>,
}

impl Server {
    /// Whether it has stopped: the process this launch started has ended, the server's own
    /// process has ended, and its job folder is free.
    fn gone(&mut self) -> bool {
        let child_ended = self.child.as_mut().is_none_or(|child| matches!(child.try_wait(), Ok(Some(_))));
        child_ended && !self.process.is_some_and(|p| p.alive()) && !held(&self.record.root)
    }

    fn pid(&self) -> u32 {
        self.process.map_or_else(|| self.child.as_ref().map_or(self.record.pid, Child::id), |p| p.pid)
    }
}

#[derive(Default)]
struct Inner {
    server: Option<Server>,
    info: Option<ServerInfo>,
    bootstrap: Option<Bootstrap>,
    starting: bool,
    /// The last start failed while installing, so Try Again may make a new environment.
    install_failed: bool,
    lines: VecDeque<String>,
}

#[derive(Clone)]
pub struct BackendManager {
    inner: Arc<Mutex<Inner>>,
    data_dir: PathBuf,
    /// While a start is under way: the install command running, or the server not yet answering,
    /// so a quit then stops it instead of leaving it behind.
    starting: RunningInstall,
    /// The key of the server being started, so a quit that ends it can remove the files that hold
    /// it (on Windows a server can only be ended, and leaves them).
    starting_key: Arc<Mutex<Option<String>>>,
    awake: Arc<Mutex<KeepAwake>>,
}

enum Failure {
    Install(String),
    Server(String),
}

impl BackendManager {
    pub fn new(data_dir: PathBuf) -> Self {
        Self {
            inner: Arc::default(),
            data_dir,
            starting: RunningInstall::default(),
            starting_key: Arc::default(),
            awake: Arc::default(),
        }
    }

    fn server_log(&self) -> PathBuf {
        self.data_dir.join("backend.log")
    }

    pub fn info(&self) -> ServerInfo {
        let inner = self.inner.lock().unwrap();
        inner.info.clone().unwrap_or(ServerInfo {
            base_url: String::new(),
            token: String::new(),
            port: 0,
            ready: false,
            error: inner.bootstrap.as_ref().and_then(|b| b.error.clone()),
        })
    }

    pub fn bootstrap(&self) -> Option<Bootstrap> {
        self.inner.lock().unwrap().bootstrap.clone()
    }

    fn secrets(&self) -> Vec<String> {
        let inner = self.inner.lock().unwrap();
        inner.server.iter().map(|s| s.record.token.clone()).collect()
    }

    fn redact(&self, text: &str) -> String {
        let secrets = self.secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        logs::redact(text, &refs, logs::home_dir().as_deref())
    }

    // ------------------------------------------------------------------ start

    /// Starts (or attaches to) the server in the background. Does nothing while a start is under
    /// way or a server is up; Try Again after a failure calls it again.
    pub fn start_async(&self, app: AppHandle) {
        self.begin(app, false);
    }

    /// Stops the server and starts it again, in the background. Does nothing while a start (or
    /// another restart) is under way, so a second request never stops the server the first one
    /// is starting.
    pub fn restart_async(&self, app: AppHandle) {
        self.begin(app, true);
    }

    fn begin(&self, app: AppHandle, restart: bool) {
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.starting || (!restart && inner.info.as_ref().is_some_and(|i| i.ready)) {
                return;
            }
            inner.starting = true;
            inner.lines.clear();
        }
        let manager = self.clone();
        std::thread::spawn(move || {
            let outcome = if restart { manager.shutdown(STOP_BOUND).map_err(Failure::Server) } else { Ok(()) };
            let try_again = manager.inner.lock().unwrap().install_failed;
            let outcome = outcome.and_then(|()| manager.start(&app, try_again));
            let mut inner = manager.inner.lock().unwrap();
            inner.starting = false;
            inner.install_failed = matches!(outcome, Err(Failure::Install(_)));
            drop(inner);
            match outcome {
                Ok(()) => {}
                Err(Failure::Install(message)) => {
                    let tail = logs::tail(&manager.data_dir.join("install.log"), TAIL_LINES);
                    manager.fail(&app, message, tail);
                }
                Err(Failure::Server(message)) => {
                    let tail = logs::tail(&manager.server_log(), TAIL_LINES);
                    manager.fail(&app, message, tail);
                }
            }
        });
    }

    fn start(&self, app: &AppHandle, try_again: bool) -> Result<(), Failure> {
        self.emit_bootstrap(app, "starting", "Starting Actuator…", None, None);
        if let Some(server) = self.attach(app)? {
            self.ready(app, server, None);
            return Ok(());
        }
        let developer_python = std::env::var_os("ACTUATOR_PYTHON")
            .map(PathBuf::from)
            .filter(|p| p.is_file());
        let (python, uv, waiting) = match developer_python {
            Some(python) => (python, install::usable_uv(&self.data_dir), None),
            None => {
                let env = install::ensure_env(&self.data_dir, try_again, &self.starting, &|r| {
                    self.report(app, r)
                })
                .map_err(Failure::Install)?;
                (env.python, env.uv, env.waiting)
            }
        };
        self.emit_bootstrap(app, "starting", "Starting Actuator…", None, None);
        let server = match self.spawn(&python, uv.as_deref()) {
            Ok(server) => server,
            Err(failure) => {
                self.starting.lock().unwrap().take();
                self.starting_key.lock().unwrap().take();
                // Another server took the folder first (one left starting, or one started in a
                // terminal), and this one stopped for that: that server is the one to use.
                self.attach(app)?.ok_or(failure)?
            }
        };
        self.ready(app, server, waiting);
        Ok(())
    }

    fn report(&self, app: &AppHandle, report: Report) {
        match report {
            Report::Phase(stage, message) => self.emit_bootstrap(app, stage, &message, None, None),
            Report::Line(line) => {
                let (stage, message) = {
                    let mut inner = self.inner.lock().unwrap();
                    inner.lines.push_back(line.to_string());
                    while inner.lines.len() > TAIL_LINES {
                        inner.lines.pop_front();
                    }
                    let current = inner.bootstrap.clone();
                    (
                        current.as_ref().map_or("installing".to_string(), |b| b.stage.clone()),
                        current.map_or(String::new(), |b| b.message),
                    )
                };
                self.emit_bootstrap_owned(app, stage, message, None, None);
            }
        }
    }

    fn emit_bootstrap(
        &self,
        app: &AppHandle,
        stage: &str,
        message: &str,
        error: Option<String>,
        tail: Option<String>,
    ) {
        self.emit_bootstrap_owned(app, stage.to_string(), message.to_string(), error, tail);
    }

    fn emit_bootstrap_owned(
        &self,
        app: &AppHandle,
        stage: String,
        message: String,
        error: Option<String>,
        tail: Option<String>,
    ) {
        let tail = tail.or_else(|| {
            let inner = self.inner.lock().unwrap();
            (!inner.lines.is_empty()).then(|| inner.lines.iter().cloned().collect::<Vec<_>>().join("\n"))
        });
        let payload = Bootstrap {
            stage,
            message: self.redact(&message),
            error: error.map(|e| self.redact(&e)),
            log_tail: tail.map(|t| self.redact(&t)),
        };
        self.inner.lock().unwrap().bootstrap = Some(payload.clone());
        emit_page(app, "actuator:bootstrap", &payload, Some("__ACTUATOR_BOOTSTRAP__"));
    }

    fn fail(&self, app: &AppHandle, message: String, tail: Option<String>) {
        self.emit_bootstrap(app, "error", &message, Some(message.clone()), tail);
    }

    /// The server is the one to use. `waiting`: the sentence saying an update waits, shown once
    /// the screens are up.
    fn ready(&self, app: &AppHandle, server: Server, waiting: Option<String>) {
        let info = info_of(&server.record);
        let folder = std::fs::canonicalize(&server.record.root).unwrap_or_else(|_| server.record.root.clone());
        if let Some(bytes) = path_bytes(&folder) {
            let _ = std::fs::write(self.data_dir.join(LAST_FOLDER), bytes);
        }
        {
            let mut inner = self.inner.lock().unwrap();
            inner.server = Some(server);
            inner.info = Some(info.clone());
            inner.lines.clear();
        }
        // Only now that a quit finds the server where it stops it.
        self.starting.lock().unwrap().take();
        self.starting_key.lock().unwrap().take();
        self.emit_bootstrap(app, "ready", "Actuator is ready.", None, None);
        emit_page(app, "actuator:server-ready", &info, Some("__ACTUATOR_SERVER__"));
        if let Some(sentence) = waiting {
            self.emit_bootstrap(app, "updating", &sentence, None, None);
        }
    }

    /// The job folder of the server this app used last, while it is there.
    fn last_folder(&self) -> Option<PathBuf> {
        let saved = std::fs::read(self.data_dir.join(LAST_FOLDER)).ok()?;
        std::fs::canonicalize(path_from_bytes(saved)?).ok()
    }

    /// The server to use that is already running, if one is: on the folder of the server this
    /// app used last, when that is not the folder it would use now, then on the folder it would
    /// use now. Every server found is taken over ([`take_over`](Self::take_over)).
    fn attach(&self, app: &AppHandle) -> Result<Option<Server>, Failure> {
        let runtime = runtime_dir();
        let folder = job_folder().and_then(|f| std::fs::canonicalize(f).ok());
        if let Some(last) = self.last_folder().filter(|last| folder.as_ref() != Some(last)) {
            if let Some(found) = holder(&last, runtime.as_deref(), HOLD_BOUND).map_err(Failure::Server)? {
                if let Some(server) = self.take_over(app, found, false)? {
                    return Ok(Some(server));
                }
            }
        }
        let Some(folder) = folder else {
            return Ok(None);
        };
        match holder(&folder, runtime.as_deref(), HOLD_BOUND).map_err(Failure::Server)? {
            Some(found) => self.take_over(app, found, true),
            None => Ok(None),
        }
    }

    /// What becomes of a server found running ([`decide`]): used, stopped, or waited for.
    fn take_over(&self, app: &AppHandle, found: Found, here: bool) -> Result<Option<Server>, Failure> {
        let developer = std::env::var_os("ACTUATOR_PYTHON").is_some();
        let drivable = developer || install::drivable(found.version.as_deref());
        let busy = busy(&found.record);
        let version = found.version.clone();
        let mut server = Server { record: found.record, process: found.process, child: None };
        match decide(drivable, busy, here) {
            Decision::Use => Ok(Some(server)),
            Decision::Stop => {
                stop(&mut server, STOP_BOUND).map_err(Failure::Server)?;
                Ok(None)
            }
            Decision::Ask => {
                let which = version.map_or_else(|| "another version of Actuator".to_string(), |v| format!("Actuator {v}"));
                let sentence = format!(
                    "A run started by {which} is still training, and this version of Actuator cannot \
                     show it. Wait for It opens Actuator once the run ends. Stop and Update stops it \
                     now and no model is made from it. Any progress it saved stays in its folder, so \
                     Resume can carry on from it."
                );
                let choice = crate::ask(app, "A run is still training", &sentence, "Wait for It", "Stop and Update");
                if choice != crate::Choice::Stop {
                    self.wait_for(app, &mut server, &which);
                }
                stop(&mut server, STOP_BOUND).map_err(Failure::Server)?;
                Ok(None)
            }
        }
    }

    /// Waits for a run on a server these screens cannot drive to end (or for the server to go),
    /// keeping the computer awake meanwhile.
    fn wait_for(&self, app: &AppHandle, server: &mut Server, which: &str) {
        let message = format!("A run started by {which} is still training. Actuator opens once it ends.");
        self.emit_bootstrap(app, "starting", &message, None, None);
        while !server.gone() && busy(&server.record) != Some(false) {
            self.awake.lock().unwrap().ensure(&self.data_dir, &server.record.root);
            std::thread::sleep(WAIT_POLL);
        }
    }

    fn spawn(&self, python: &Path, uv: Option<&Path>) -> Result<Server, Failure> {
        std::fs::create_dir_all(&self.data_dir)
            .map_err(|e| Failure::Server(format!("Actuator could not create its folder: {e}")))?;
        let port = pick_free_port().map_err(Failure::Server)?;
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let (stdout, stderr) = match logs::create_private(&self.server_log()) {
            Ok(file) => match file.try_clone() {
                Ok(copy) => (Stdio::from(file), Stdio::from(copy)),
                Err(_) => (Stdio::from(file), Stdio::null()),
            },
            Err(_) => (Stdio::null(), Stdio::null()),
        };
        let mut cmd = install::command(python);
        cmd.args(["-m", "actuator.cli", "serve", "--host", "127.0.0.1", "--port", &port.to_string()])
            .env("ACTUATOR_SERVER_TOKEN", &token)
            // Its output goes to the server log: the address that carries the key stays out of it.
            .env("ACTUATOR_DESKTOP_MANAGED", "1")
            .env("DO_NOT_TRACK", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr);
        // The server finds the programs it runs on PATH (uv for add-ons, `ollama` for Add to
        // Ollama), and an app opened from Finder gets only the system's folders, so uv's folder
        // comes first and the usual install folders that exist come after the inherited ones.
        let inherited = std::env::var_os("PATH").unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        let dirs: Vec<PathBuf> = uv
            .and_then(Path::parent)
            .filter(|d| !d.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .into_iter()
            .chain(std::env::split_paths(&inherited))
            .chain(install::extra_bin_dirs().into_iter().filter(|d| d.is_dir()))
            .filter(|d| seen.insert(d.clone()))
            .collect();
        if let Ok(joined) = std::env::join_paths(dirs) {
            cmd.env("PATH", joined);
        }
        *self.starting_key.lock().unwrap() = Some(token.clone());
        let mut child = cmd
            .spawn()
            .map_err(|e| Failure::Server(format!("Actuator's server could not be started: {e}")))?;
        *self.starting.lock().unwrap() = Some(child.id());

        let deadline = Instant::now() + READY_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => {
                    return Err(Failure::Server(
                        "Actuator's server stopped while starting. Copy Diagnostics shows why.".into(),
                    ));
                }
                Ok(None) => {}
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(Failure::Server(format!("Actuator's server could not be checked: {e}")));
                }
            }
            if http(port, &token, "GET", "/v0/version", Duration::from_secs(2)).is_ok() {
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                remove_records(&token);
                return Err(Failure::Server(
                    "Actuator's server did not start within a minute. Copy Diagnostics shows why.".into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        // The server's own record names its process (on Windows not the one started here) and its
        // folder as it resolved it; it is written before the server answers.
        let record = runtime_dir().and_then(|dir| record_with_key(&dir, &token)).unwrap_or(Record {
            pid: child.id(),
            port,
            token,
            root: job_folder().unwrap_or_default(),
        });
        let process = Process::of(record.pid);
        Ok(Server { record, process, child: Some(child) })
    }

    // ------------------------------------------------------------------ while running

    fn endpoint(&self) -> Option<(u16, String)> {
        let inner = self.inner.lock().unwrap();
        let info = inner.info.as_ref().filter(|i| i.ready)?;
        Some((info.port, info.token.clone()))
    }

    /// The server's job list now. `Ok(None)`: no server is up. `Err`: one is, and did not answer.
    pub fn jobs(&self) -> Result<Option<Vec<Job>>, ()> {
        let Some((port, token)) = self.endpoint() else {
            return Ok(None);
        };
        let body = http(port, &token, "GET", "/v0/jobs", Duration::from_secs(5)).map_err(|_| ())?;
        parse_jobs(&body).map(Some).ok_or(())
    }

    /// Runs queued or running now, asked of the server at this moment. `Err` when a server is up
    /// and did not say, which callers treat as a run being active.
    pub fn active_now(&self) -> Result<ActiveJobCounts, ()> {
        Ok(self.jobs()?.map(|jobs| counts(&jobs)).unwrap_or_default())
    }

    /// Whether the server this launch is using has gone.
    pub fn server_gone(&self) -> bool {
        self.inner.lock().unwrap().server.as_mut().is_some_and(Server::gone)
    }

    /// Keeps the computer awake while the server in use has a job queued or running
    /// ([`KeepAwake`]); the keeping ends by itself when none has.
    pub fn keep_awake(&self) {
        let folder = self.inner.lock().unwrap().server.as_ref().map(|s| s.record.root.clone());
        if let Some(folder) = folder {
            self.awake.lock().unwrap().ensure(&self.data_dir, &folder);
        }
    }

    /// Records that the server went away on its own, and says so in the window.
    pub fn lost(&self, app: &AppHandle) {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.server = None;
            inner.info = None;
        }
        let tail = logs::tail(&self.server_log(), TAIL_LINES);
        self.fail(app, "Actuator's server stopped unexpectedly. Try Again starts it.".into(), tail);
    }

    pub fn diagnostics(&self) -> String {
        let bootstrap = self.bootstrap();
        let mut report = format!(
            "Actuator {} on {} {}\nState: {}\n",
            install::APP_VERSION,
            std::env::consts::OS,
            std::env::consts::ARCH,
            bootstrap.as_ref().map_or("not started".into(), |b| match &b.error {
                Some(error) => format!("{} ({error})", b.stage),
                None => b.stage.clone(),
            }),
        );
        for (title, path) in [
            ("Install log", self.data_dir.join("install.log")),
            ("Server log", self.server_log()),
        ] {
            report.push_str(&format!("\n--- {title} ---\n"));
            report.push_str(&logs::tail(&path, 400).unwrap_or_else(|| "(empty)".into()));
            report.push('\n');
        }
        self.redact(&report)
    }

    // ------------------------------------------------------------------ stop

    /// Stops a start under way: the install command, or a server not yet answering.
    pub fn stop_starting(&self) {
        if let Some(pid) = self.starting.lock().unwrap().take() {
            terminate(pid);
        }
        if let Some(key) = self.starting_key.lock().unwrap().take() {
            // On Windows it was ended, and could not remove the files that hold its key.
            if cfg!(windows) {
                remove_records(&key);
            }
        }
    }

    /// Lets the server go on without this app; it keeps its job folder, so the next launch
    /// attaches to it.
    pub fn detach(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.server = None;
        inner.info = None;
    }

    /// Stops the server ([`stop`]). `Err` with the sentence to show when it is still running; the
    /// app then keeps it, and goes on showing it.
    pub fn shutdown(&self, bound: Duration) -> Result<(), String> {
        self.stop_starting();
        let server = {
            let mut inner = self.inner.lock().unwrap();
            inner.info = None;
            inner.server.take()
        };
        let Some(mut server) = server else {
            return Ok(());
        };
        stop(&mut server, bound).inspect_err(|_| {
            let mut inner = self.inner.lock().unwrap();
            inner.info = Some(info_of(&server.record));
            inner.server = Some(server);
        })
    }
}

/// What becomes of a server found running when the app starts.
#[derive(Debug, PartialEq)]
enum Decision {
    Use,
    Stop,
    /// A run is going on a server these screens cannot drive: wait for it, or stop it.
    Ask,
}

/// `here`: it serves the folder the app uses now (else the one the app used last). `busy`: it has
/// a job queued or running (`None`: it did not say, read as busy). A server the screens can drive
/// is used on the folder in use, and elsewhere while it has a run (the folder now chosen is used
/// once that server is restarted); an idle one is stopped, losing nothing.
fn decide(drivable: bool, busy: Option<bool>, here: bool) -> Decision {
    match (drivable, busy) {
        (true, _) if here => Decision::Use,
        (true, Some(true) | None) => Decision::Use,
        (_, Some(false)) => Decision::Stop,
        (false, _) => Decision::Ask,
    }
}

fn info_of(record: &Record) -> ServerInfo {
    ServerInfo {
        base_url: format!("http://127.0.0.1:{}", record.port),
        token: record.token.clone(),
        port: record.port,
        ready: true,
        error: None,
    }
}

/// A path as the bytes it is kept as in `server-folder`: its own bytes on Unix, UTF-8 on Windows
/// (`None` for a Windows path that is not, which is then not kept).
fn path_bytes(path: &Path) -> Option<Vec<u8>> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(path.as_os_str().as_bytes().to_vec())
    }
    #[cfg(windows)]
    {
        path.to_str().map(|text| text.as_bytes().to_vec())
    }
}

fn path_from_bytes(bytes: Vec<u8>) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Some(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
    }
    #[cfg(windows)]
    {
        String::from_utf8(bytes).ok().map(PathBuf::from)
    }
}

/// Whether the server has a job queued or running; `None` when it did not say.
fn busy(record: &Record) -> Option<bool> {
    let body = http(record.port, &record.token, "GET", "/v0/jobs", Duration::from_secs(5)).ok()?;
    parse_jobs(&body).map(|jobs| jobs.iter().any(Job::active))
}

/// Asks the server to stop and waits until it is gone: its process ended and its folder free.
/// Past `bound` it is killed. Then every run still going in its folder is ended and waited for:
/// the processes a killed server started, and the runs it took over from a server that had
/// stopped, which are not its children ([`recorded_jobs`]). `Err`: the sentence to show when one
/// of them, or the server, still runs.
fn stop(server: &mut Server, bound: Duration) -> Result<(), String> {
    if !server.gone() {
        ask_to_stop(server, bound);
    }
    let mut jobs: Vec<Process> = Vec::new();
    if !server.gone() {
        // Each job runs in a session of its own, so it would outlive a killed server: found
        // first, ended after.
        #[cfg(unix)]
        {
            jobs = server.process.map(|p| p.children()).unwrap_or_default();
        }
        // The process this launch started (on Windows the environment's python.exe, with the
        // server and everything it started), then the server's own, if it still runs.
        if let Some(child) = server.child.as_mut() {
            #[cfg(unix)]
            let _ = child.kill();
            #[cfg(windows)]
            let _ = crate::process::kill_tree(child.id());
        }
        if let Some(process) = server.process {
            process.kill();
        }
    }
    // Whether the server stopped on its own or was killed: a run it took over from a server that
    // had stopped is found by its record in the folder only.
    let (runners, unsure) = recorded_jobs(&server.record.root);
    for job in runners {
        if !jobs.contains(&job) {
            jobs.push(job);
        }
    }
    end(&jobs);
    wait_until(KILL_BOUND, || server.gone() && jobs.iter().all(|j| !j.alive()));
    let left: Vec<u32> = jobs.iter().filter(|j| j.alive()).map(|j| j.pid).collect();
    // A recorded process that could not be confirmed as its job's runner is never signalled: named.
    let unsure: Vec<u32> = unsure.into_iter().filter(|pid| !left.contains(pid)).collect();
    if !server.gone() {
        return Err(format!(
            "Actuator could not stop its server (process {}), so a run may still be training. \
             Restart the computer to stop it.",
            server.pid()
        ));
    }
    // A killed server cannot remove the two files that hold its key.
    remove_records(&server.record.token);
    not_stopped(&left, &unsure).map_or(Ok(()), Err)
}

/// The sentence for the runs [`stop`] left: `left`, runs it was training that would not stop;
/// `unsure`, processes recorded as its runs that it could not confirm, and so never signalled.
/// `None` when there are none.
fn not_stopped(left: &[u32], unsure: &[u32]) -> Option<String> {
    let named = |ids: &[u32]| {
        let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
        format!("process{} {}", if ids.len() > 1 { "es" } else { "" }, ids.join(", "))
    };
    let unconfirmed = "a process recorded as one of its runs, which Actuator could not confirm";
    let what = match (left.is_empty(), unsure.is_empty()) {
        (true, true) => return None,
        (false, true) => format!("a run it was training ({})", named(left)),
        (true, false) => format!("{unconfirmed} ({})", named(unsure)),
        (false, false) => format!("a run it was training ({}), nor {unconfirmed} ({})", named(left), named(unsure)),
    };
    let (they, them) = if left.len() + unsure.len() > 1 { ("They", "them") } else { ("It", "it") };
    Some(format!(
        "Actuator stopped its server, but not {what}. {they} may still be running. Restart the computer to stop {them}."
    ))
}

/// Ends `jobs` as the server ends a run (`_stop`, `actuator/server/jobs.py`): on macOS and Linux
/// SIGTERM to each one's process group, [`JOB_GRACE`] to stop, then SIGKILL; on Windows each one
/// with every process it started. Every signal checks first that the process is still the one
/// seen ([`Process`]).
fn end(jobs: &[Process]) {
    if jobs.is_empty() {
        return;
    }
    #[cfg(unix)]
    {
        jobs.iter().for_each(|j| {
            j.signal_group(libc::SIGTERM);
        });
        wait_until(JOB_GRACE, || jobs.iter().all(|j| !j.alive()));
        jobs.iter().for_each(|j| {
            j.signal_group(libc::SIGKILL);
        });
    }
    #[cfg(windows)]
    jobs.iter().for_each(|j| {
        j.kill();
    });
}

/// A job's record of its process (`process.json`, written by `JobStore._record_process`,
/// `actuator/server/jobs.py`): the runner's process id, its start time as the server read it
/// (`null` where it could not) and, on Linux, the boot it started in. Any other field is passed
/// over.
#[derive(Deserialize)]
struct JobProcess {
    pid: u32,
    started: Option<String>,
    boot_id: Option<String>,
}

/// The runs going in `folder`, from each job folder's record of its process, held to the checks
/// the server holds the same record to before it signals it ([`Process::recorded`]): the
/// processes that are their job's runner, to be ended, and the ids of those that could not be
/// confirmed, never signalled. A record whose process has ended, or that names another program
/// or another boot, is passed over and nothing is signalled.
fn recorded_jobs(folder: &Path) -> (Vec<Process>, Vec<u32>) {
    let (mut runners, mut unsure) = (Vec::new(), Vec::new());
    let Ok(entries) = std::fs::read_dir(folder) else {
        return (runners, unsure);
    };
    for entry in entries.flatten() {
        let Some(record) = std::fs::read_to_string(entry.path().join(JOB_PROCESS))
            .ok()
            .and_then(|text| serde_json::from_str::<JobProcess>(&text).ok())
        else {
            continue;
        };
        let Some(started) = record.started.as_deref() else {
            continue;
        };
        // The folder's name is the job's id, which its runner names on its command line before
        // its exit-code file (`JobStore._run`).
        let job_id = entry.file_name().to_string_lossy().into_owned();
        match Process::recorded(record.pid, started, &job_id, record.boot_id.as_deref()) {
            Recorded::Runner(process) => runners.push(process),
            Recorded::Unsure(pid) => unsure.push(pid),
            Recorded::Other => {}
        }
    }
    (runners, unsure)
}

/// SIGTERM, and the wait within `bound` for the server's own shutdown (which stops its runs). On
/// Windows no signal reaches it: its runs are cancelled through the Job API (each request
/// returns once its run has stopped), and it is then killed by [`stop`].
fn ask_to_stop(server: &mut Server, bound: Duration) {
    #[cfg(windows)]
    {
        cancel_runs(server.record.port, &server.record.token, bound);
    }
    #[cfg(unix)]
    {
        match server.child.as_ref() {
            // This launch's own process, not yet collected, so its id is still its own.
            // SAFETY: plain kill(2) on that id.
            Some(child) => unsafe {
                libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
            },
            None => {
                if let Some(process) = server.process {
                    process.terminate();
                }
            }
        }
        wait_until(bound, || server.gone());
    }
}

/// Polls `done` until it holds or `bound` passes; whether it held.
fn wait_until(bound: Duration, mut done: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + bound;
    loop {
        if done() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Whether the lock file at `path` is held by a process now. Taking it here, when it is free,
/// lasts only as long as the check.
pub fn lock_held(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    match file.try_lock() {
        Ok(()) => {
            let _ = file.unlock();
            false
        }
        Err(std::fs::TryLockError::WouldBlock) => true,
        Err(std::fs::TryLockError::Error(_)) => false,
    }
}

/// Whether a server holds `folder` now: its lock is taken, and the system frees it the moment
/// the server's process ends, however it ends.
fn held(folder: &Path) -> bool {
    lock_held(&folder.join(LOCK))
}

/// The server holding `folder` (canonical), with its answer to `/v0/version` and its process:
/// `None` once no server holds it. One that holds it without answering yet (starting, or stopping)
/// is waited for until it answers or lets go, within `bound`; past that it is named in the error.
/// On Windows a server that answers for the folder without holding it (0.2.0 and 0.2.1 took no
/// lock there) is found too.
fn holder(folder: &Path, runtime: Option<&Path>, bound: Duration) -> Result<Option<Found>, String> {
    let deadline = Instant::now() + bound;
    loop {
        let locked = held(folder);
        if !locked && !cfg!(windows) {
            return Ok(None);
        }
        if let Some(found) = runtime.and_then(|dir| answering(folder, dir)) {
            return Ok(Some(found));
        }
        if !locked {
            return Ok(None);
        }
        if Instant::now() >= deadline {
            // The process id the server writes into its lock names it; Windows keeps a locked
            // file's first byte from being read, so there it is left out.
            let process = std::fs::read_to_string(folder.join(LOCK))
                .ok()
                .and_then(|text| text.trim().parse::<u32>().ok())
                .map(|pid| format!(" (process {pid})"))
                .unwrap_or_default();
            return Err(format!(
                "Your Actuator folder, {}, is kept by another Actuator server{process} that Actuator \
                 cannot reach. Restart your computer to stop it, then open Actuator.",
                folder.display()
            ));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The server in `runtime`'s records serving `folder` that answers with its key now, with its
/// process as it runs: read between two answers, so the id cannot have passed to another program
/// in between. Records left by servers that have ended are passed over: their port is closed, or
/// another program's, which never takes their key.
fn answering(folder: &Path, runtime: &Path) -> Option<Found> {
    records(runtime)
        .into_iter()
        .filter(|record| std::fs::canonicalize(&record.root).is_ok_and(|root| root == folder))
        .find_map(|record| {
            let ask = || http(record.port, &record.token, "GET", "/v0/version", Duration::from_secs(2)).ok();
            ask()?;
            let process = Process::of(record.pid);
            let body = ask()?;
            let version = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get("actuator")?.as_str().map(str::to_string));
            Some(Found { record, version, process })
        })
}

/// Every server record in `runtime` that reads.
fn records(runtime: &Path) -> Vec<Record> {
    let Ok(entries) = std::fs::read_dir(runtime) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("serve-") && name.ends_with(".json")
        })
        .filter_map(|entry| serde_json::from_str::<Record>(&std::fs::read_to_string(entry.path()).ok()?).ok())
        .collect()
}

fn record_with_key(runtime: &Path, token: &str) -> Option<Record> {
    records(runtime).into_iter().find(|record| record.token == token)
}

/// Removes the two files that hold a server's key (`serve-<pid>.json` and `serve-<pid>-open.html`,
/// named after the server's own process), found by the key itself, so no other server's are ever
/// touched.
fn remove_records(token: &str) {
    let Some(dir) = runtime_dir() else {
        return;
    };
    if let Some(record) = record_with_key(&dir, token) {
        let _ = std::fs::remove_file(dir.join(format!("serve-{}.json", record.pid)));
        let _ = std::fs::remove_file(dir.join(format!("serve-{}-open.html", record.pid)));
    }
}

/// Whether the server on `folder` has a job queued or running, for the keep-awake helper: false
/// once it says none is, or once it is gone (no longer holding the folder or answering for it).
/// One that holds the folder without answering is taken to be as it was.
pub fn training(folder: &Path) -> bool {
    match runtime_dir().and_then(|dir| answering(folder, &dir)) {
        Some(found) => busy(&found.record) != Some(false),
        None => held(folder),
    }
}

fn offline_mode_from(env_vals: [Option<&str>; 2], saved_offline: Option<bool>) -> bool {
    let mut any_non_empty = false;
    for val in env_vals.into_iter().flatten() {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            any_non_empty = true;
            if matches!(trimmed.to_ascii_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE") {
                return true;
            }
        }
    }
    if any_non_empty {
        return false;
    }
    saved_offline.unwrap_or(false)
}

/// Whether Offline mode is active, decided as `actuator serve` decides it (`offline_now` and
/// `apply`, `actuator/server/settings.py`): `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` when set
/// (true if either is truthy for `1`, `on`, `yes`, `true`, case-insensitive; false if either is
/// non-empty and neither is truthy), else `offline` saved in `settings.json`.
pub fn offline_mode() -> bool {
    let hf = std::env::var("HF_HUB_OFFLINE").ok();
    let tr = std::env::var("TRANSFORMERS_OFFLINE").ok();
    let saved = runtime_dir()
        .and_then(|dir| std::fs::read_to_string(dir.parent()?.join("settings.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|settings| settings.get("offline")?.as_bool());
    offline_mode_from([hf.as_deref(), tr.as_deref()], saved)
}

/// The folder the server keeps its jobs in, decided as `actuator serve` decides it (`apply`,
/// `actuator/server/settings.py`; `home`, `actuator/recipes/hardware.py`): `ACTUATOR_HOME` when
/// set, else the folder saved in Settings when it is there, else `Actuator` in the home folder.
fn job_folder() -> Option<PathBuf> {
    let home = logs::home_dir().map(PathBuf::from);
    if let Some(set) = std::env::var("ACTUATOR_HOME").ok().filter(|v| !v.is_empty()) {
        // Python's `expanduser` for the one form a variable holds unexpanded.
        return match set.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                home.map(|h| h.join(rest.trim_start_matches(['/', '\\'])))
            }
            _ => Some(PathBuf::from(set)),
        };
    }
    let saved = runtime_dir()
        .and_then(|dir| std::fs::read_to_string(dir.parent()?.join("settings.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|settings| settings.get("runs_folder")?.as_str().map(PathBuf::from))
        .filter(|folder| folder.is_dir());
    saved.or_else(|| home.map(|h| h.join("Actuator")))
}

/// Where `actuator serve` writes its record of itself (`runtime_dir`, `actuator/server/cli.py`);
/// the server has this app's environment, so the same folder.
fn runtime_dir() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = logs::home_dir().map(PathBuf::from);
    if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library").join("Application Support").join("Actuator").join("runtime"))
    } else if cfg!(windows) {
        set("LOCALAPPDATA")
            .or_else(|| home.map(|h| h.join("AppData").join("Local")))
            .map(|l| l.join("Actuator").join("runtime"))
    } else {
        set("XDG_DATA_HOME")
            .or_else(|| home.map(|h| h.join(".local").join("share")))
            .map(|d| d.join("actuator").join("runtime"))
    }
}

/// Stops a process this launch started and has not collected (an install step, a server not yet
/// answering), so its id is still its own: SIGTERM, or on Windows the process and what it started.
fn terminate(pid: u32) {
    #[cfg(unix)]
    // SAFETY: plain kill(2) on a process id.
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGTERM);
    }
    #[cfg(windows)]
    {
        let _ = crate::process::kill_tree(pid);
    }
}

/// Windows has no signal that reaches the server, so its runs are cancelled through the Job API
/// (each request returns once the run has stopped) before it is killed.
#[cfg(windows)]
fn cancel_runs(port: u16, token: &str, bound: Duration) {
    let Ok(body) = http(port, token, "GET", "/v0/jobs", Duration::from_secs(5)) else {
        return;
    };
    for job in parse_jobs(&body).unwrap_or_default().iter().filter(|j| j.active()) {
        let _ = http(port, token, "POST", &format!("/v0/jobs/{}/cancel", job.id), bound);
    }
}

fn pick_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Actuator could not find a free local port: {e}"))?;
    listener
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("Actuator could not find a free local port: {e}"))
}

/// One request to the local server with its key; the body of a 2xx reply.
fn http(port: u16, token: &str, method: &str, path: &str, timeout: Duration) -> Result<String, String> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800)).map_err(|e| e.to_string())?;
    let _ = stream.set_read_timeout(Some(timeout));
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).map_err(|e| e.to_string())?;
    let mut response = String::new();
    stream.read_to_string(&mut response).map_err(|e| e.to_string())?;
    let status = response.split_whitespace().nth(1).unwrap_or("");
    if !status.starts_with('2') {
        return Err(format!("status {status}"));
    }
    Ok(response.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default())
}

/// Dispatches `name` as a DOM event on the page with `detail`, and keeps it in `global` when
/// given, which is how the page listens (`window.addEventListener("actuator:…")`).
pub fn emit_page<T: Serialize>(app: &AppHandle, name: &str, detail: &T, global: Option<&str>) {
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    let Ok(json) = serde_json::to_string(detail) else {
        return;
    };
    let keep = global.map(|g| format!("window.{g} = {json};")).unwrap_or_default();
    let _ = window.eval(format!(
        "{keep}window.dispatchEvent(new CustomEvent({name:?}, {{ detail: {json} }}));"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_mode_checks_both_env_vars_before_saved_setting() {
        assert!(offline_mode_from([Some("0"), Some("1")], Some(false)));
        assert!(offline_mode_from([Some("false"), Some("true")], None));
        assert!(offline_mode_from([Some("yes"), Some("0")], Some(false)));
        assert!(!offline_mode_from([Some("0"), None], Some(true)));
        assert!(!offline_mode_from([Some("false"), Some("0")], Some(true)));
        assert!(offline_mode_from([None, None], Some(true)));
        assert!(offline_mode_from([Some(""), Some("  ")], Some(true)));
        assert!(!offline_mode_from([None, None], None));
    }

    #[test]
    fn pick_free_port_returns_nonzero_port() {
        assert!(pick_free_port().expect("allocate loopback port") > 0);
    }

    #[test]
    fn new_backend_starts_not_ready() {
        let info = BackendManager::new(PathBuf::from("unused")).info();
        assert!(!info.ready);
        assert_eq!(info.port, 0);
        assert!(info.error.is_none());
    }

    #[test]
    fn jobs_are_read_and_a_bad_reply_is_never_read_as_idle() {
        let payload = r#"{"jobs":[
            {"id":"1","kind":"train","status":"running","project":"Poems","progress":{"fraction":0.25}},
            {"id":"2","kind":"train","status":"queued"},
            {"id":"3","kind":"export","status":"queued"},
            {"id":"4","kind":"train","status":"finished","ended":"completed"}
        ]}"#;
        let jobs = parse_jobs(payload).expect("a job list");
        let active = counts(&jobs);
        assert_eq!((active.running, active.queued), (1, 2));
        assert_eq!(jobs[0].fraction, Some(0.25));
        assert_eq!(jobs[3].ended.as_deref(), Some("completed"));
        for bad in ["", "{}", "not json", "<html>502</html>"] {
            assert_eq!(parse_jobs(bad), None, "{bad:?}");
        }
    }

    /// Which server a launch uses, stops or asks about: never one with a run stopped unasked,
    /// never one these screens cannot drive used, never one left running unseen.
    #[test]
    fn a_server_found_running_is_used_stopped_or_asked_about() {
        use Decision::*;
        for (drivable, busy, here, decision) in [
            (true, Some(false), true, Use),
            (true, Some(true), true, Use),
            (true, None, true, Use),
            (true, Some(true), false, Use),
            (true, None, false, Use),
            (true, Some(false), false, Stop),
            (false, Some(false), true, Stop),
            (false, Some(false), false, Stop),
            (false, Some(true), true, Ask),
            (false, None, true, Ask),
            (false, Some(true), false, Ask),
        ] {
            assert_eq!(decide(drivable, busy, here), decision, "{drivable} {busy:?} {here}");
        }
    }

    /// A launch finds a running server by its job folder's lock alone: a record left by a server
    /// that has ended, its process id now a live program's (as after a restart of the computer),
    /// is never waited for; a server holding the lock is found by its record once it answers with
    /// its key; and one that holds the lock without answering ends the wait the moment it lets go.
    #[cfg(not(windows))]
    #[test]
    fn a_launch_waits_only_for_a_server_that_holds_the_job_folder() {
        let dir = std::env::temp_dir().join(format!("actuator-holder-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (folder, runtime) = (dir.join("jobs"), dir.join("runtime"));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::create_dir_all(&runtime).unwrap();
        let folder = std::fs::canonicalize(&folder).unwrap();
        let record = |pid: u32, port: u16, token: &str| {
            serde_json::json!({ "pid": pid, "port": port, "token": token, "root": folder }).to_string()
        };
        let closed = pick_free_port().unwrap();
        let alive = std::process::id();
        std::fs::write(runtime.join(format!("serve-{alive}.json")), record(alive, closed, "left-behind")).unwrap();
        std::fs::write(folder.join(LOCK), format!("{alive}\n")).unwrap();
        let bound = Duration::from_secs(20);

        let start = Instant::now();
        assert!(holder(&folder, Some(&runtime), bound).unwrap().is_none());
        assert!(start.elapsed() < Duration::from_secs(1), "waited for a server that is not there");

        let lock = std::fs::File::open(folder.join(LOCK)).unwrap();
        lock.try_lock().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            // Two answers: the process is read between them.
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 1024];
                let read = stream.read(&mut request).unwrap();
                assert!(String::from_utf8_lossy(&request[..read]).contains("Bearer live-key"));
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 22\r\n\r\n{\"actuator\": \"0.2.3\"}\n")
                    .unwrap();
            }
        });
        std::fs::write(runtime.join("serve-1.json"), record(alive, port, "live-key")).unwrap();
        let found = holder(&folder, Some(&runtime), bound).unwrap().expect("the server holding the folder");
        assert_eq!((found.record.port, found.record.token.as_str()), (port, "live-key"));
        assert_eq!(found.version.as_deref(), Some("0.2.3"));
        assert_eq!(found.process.map(|p| p.pid), Some(alive));
        server.join().unwrap();

        std::fs::remove_file(runtime.join("serve-1.json")).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            lock.unlock().unwrap();
        });
        let start = Instant::now();
        assert!(holder(&folder, Some(&runtime), bound).unwrap().is_none());
        assert!(start.elapsed() < Duration::from_secs(3), "kept waiting after the server let go");
        release.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, unix))]
mod unix_tests {
    use super::*;
    use std::process::Command;

    fn server_with(child: Child) -> Server {
        let pid = child.id();
        Server {
            record: Record { pid, port: 9, token: "unused-token".into(), root: PathBuf::new() },
            process: Process::of(pid),
            child: Some(child),
        }
    }

    #[test]
    fn a_server_that_stops_on_its_signal_is_never_killed() {
        let child = Command::new("sh")
            .args(["-c", "trap 'exit 0' TERM; sleep 10 & wait $!"])
            .spawn()
            .expect("spawn trap child");
        std::thread::sleep(Duration::from_millis(100));
        let mut server = server_with(child);
        let start = Instant::now();
        assert!(stop(&mut server, Duration::from_secs(5)).is_ok());
        assert!(start.elapsed() < Duration::from_secs(2), "it waited for the bound");
    }

    /// Past the bound the server is killed, and so is a job it started in a session of its own,
    /// which would otherwise go on training with nothing showing it.
    #[test]
    fn a_server_that_ignores_its_signal_is_killed_with_what_it_started() {
        let child = Command::new("sh")
            .args([
                "-c",
                "trap '' TERM; perl -e '$SIG{TERM} = q(DEFAULT); use POSIX; POSIX::setsid(); sleep 60' & while true; do sleep 1; done",
            ])
            .spawn()
            .expect("spawn ignoring child");
        std::thread::sleep(Duration::from_millis(300));
        let mut server = server_with(child);
        let job = server.process.unwrap().children().into_iter().next().expect("the job it started");
        let start = Instant::now();
        assert!(stop(&mut server, Duration::from_millis(300)).is_ok());
        assert!(start.elapsed() >= Duration::from_millis(300));
        assert!(!server.process.unwrap().alive(), "the server is still running");
        assert!(!job.alive(), "its job is still running");
    }

    /// A run the server took over from a server that had stopped is not its child: when it has to
    /// be killed, the run is found by its job's record and ended before the server is reported
    /// stopped, once it passes the server's own checks (id, start time as the server writes it,
    /// a command line naming the runner and this job's id before its exit-code file, and on Linux
    /// this boot), with the runs folder's path holding letters that are not ASCII (macOS `ps`
    /// prints them escaped). Never signalled: a process naming this job's exit-code file but not
    /// the runner; a runner of another job; a runner in a folder whose name is not a job's id; a
    /// record whose id now names another program; one with no start time.
    #[test]
    fn a_run_taken_over_from_a_stopped_server_is_stopped_with_the_server() {
        let base = std::env::temp_dir().join(format!("actuator-taken-up-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("Données").join("été");
        let exit_file = |job: &str| dir.join(job).join("exit_code");
        // In a session of its own, as the server starts a job's runner, and the child of this
        // test, not of the server; `words` are the arguments after the script, its command line.
        let session = |words: &[&std::ffi::OsStr]| {
            Command::new("perl").args(["-e", "use POSIX; POSIX::setsid(); sleep 60"]).args(words).spawn().unwrap()
        };
        let runner = std::ffi::OsStr::new("actuator.server.runner");
        let (taken, no_module, wrong_job, not_a_job, reused, no_start) = (
            "3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6",
            "6d1c4b52-0e8a-4f3b-9c7d-2a5e8f1b3c4d",
            "c0ffee00-1234-4abc-8def-0123456789ab",
            "job-not-a-uuid",
            "8a7b6c5d-4e3f-4a1b-9c8d-7e6f5a4b3c2d",
            "1e2d3c4b-5a69-4788-9a6b-5c4d3e2f1a0b",
        );
        let mut run = session(&[runner, exit_file(taken).as_os_str(), std::ffi::OsStr::new("actuator")]);
        let mut forged = session(&[exit_file(no_module).as_os_str()]);
        let mut elsewhere = session(&[runner, exit_file("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d").as_os_str()]);
        let mut unnamed = session(&[runner, exit_file(not_a_job).as_os_str()]);
        let mut other = Command::new("sleep").arg("60").spawn().expect("spawn another program");
        let mut unread = Command::new("sleep").arg("60").spawn().expect("spawn another program");
        std::thread::sleep(Duration::from_millis(300));
        let job = Process::of(run.id()).expect("the run");
        let start = |pid: u32| crate::process::server_start_time(pid).expect("a start time");
        let boot = crate::process::this_boot();
        for (id, record) in [
            (taken, serde_json::json!({ "pid": run.id(), "started": start(run.id()), "tasks": null, "boot_id": boot, "more": 1 })),
            (no_module, serde_json::json!({ "pid": forged.id(), "started": start(forged.id()), "tasks": null, "boot_id": boot })),
            (wrong_job, serde_json::json!({ "pid": elsewhere.id(), "started": start(elsewhere.id()), "tasks": null, "boot_id": boot })),
            (not_a_job, serde_json::json!({ "pid": unnamed.id(), "started": start(unnamed.id()), "tasks": null, "boot_id": boot })),
            (reused, serde_json::json!({ "pid": other.id(), "started": "an earlier program's start", "tasks": null })),
            (no_start, serde_json::json!({ "pid": unread.id(), "started": null, "tasks": null })),
        ] {
            std::fs::create_dir_all(dir.join(id)).unwrap();
            std::fs::write(dir.join(id).join(JOB_PROCESS), format!("{record}\n")).unwrap();
        }
        // A server that does not stop on its signal, so it is killed.
        let child = Command::new("sh").args(["-c", "trap '' TERM; while true; do sleep 1; done"]).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let mut server = server_with(child);
        server.record.root = dir.clone();
        assert_eq!(stop(&mut server, Duration::from_millis(300)), Ok(()));
        assert!(!server.process.unwrap().alive(), "the server is still running");
        assert!(!job.alive(), "the run it took up is still running");
        for program in [&mut forged, &mut elsewhere, &mut unnamed, &mut other, &mut unread] {
            assert!(matches!(program.try_wait(), Ok(None)), "a process that is not the job's runner was signalled");
            let _ = program.kill();
            let _ = program.wait();
        }
        let _ = run.wait();
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A server taken over from another launch is stopped through its process as it was seen,
    /// and waited for until its folder is free.
    #[test]
    fn a_server_taken_over_is_stopped_and_waited_for() {
        let dir = std::env::temp_dir().join(format!("actuator-stop-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Holds the folder's lock as a server does (flock), until it is signalled.
        let mut holder = Command::new("perl")
            .args(["-e", "use Fcntl qw(:flock); open(my $f, '>>', $ARGV[0]) or die; flock($f, LOCK_EX) or die; sleep 60"])
            .arg(dir.join(LOCK))
            .spawn()
            .expect("spawn holder");
        assert!(wait_until(Duration::from_secs(5), || held(&dir)), "the lock was not taken");
        let pid = holder.id();
        let mut server = Server {
            record: Record { pid, port: 9, token: "unused-token".into(), root: dir.clone() },
            process: Process::of(pid),
            child: None,
        };
        assert!(stop(&mut server, Duration::from_secs(5)).is_ok());
        assert!(!held(&dir));
        let _ = holder.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
