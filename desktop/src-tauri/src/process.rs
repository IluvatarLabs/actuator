// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! A process known by its id and the moment it started. The system gives an ended process's id to
//! the next program that starts, so an id alone can name another program; every signal the shell
//! sends to a process it did not start checks, just before, that the id still has the start time
//! it was seen with.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    started: u64,
}

impl Process {
    /// The process running with this id now, `None` when none is (or it cannot be read).
    pub fn of(pid: u32) -> Option<Self> {
        start_time(pid).map(|started| Self { pid, started })
    }

    /// Whether this same process still runs.
    pub fn alive(&self) -> bool {
        start_time(self.pid) == Some(self.started)
    }

    /// Asks it to stop (SIGTERM). False when it is no longer this process.
    #[cfg(unix)]
    pub fn terminate(&self) -> bool {
        self.signal(libc::SIGTERM)
    }

    /// Ends it at once: SIGKILL, or on Windows the process with every process it started
    /// (`taskkill /T /F`). False when it is no longer this process.
    pub fn kill(&self) -> bool {
        #[cfg(unix)]
        {
            self.signal(libc::SIGKILL)
        }
        #[cfg(windows)]
        {
            self.alive() && kill_tree(self.pid)
        }
    }

    #[cfg(unix)]
    fn signal(&self, signal: libc::c_int) -> bool {
        // SAFETY: plain kill(2) on a process id checked a moment before.
        self.alive() && unsafe { libc::kill(self.pid as libc::pid_t, signal) } == 0
    }

    /// Sends `signal` to every process in this process's group when it leads one (a job runs in a
    /// session of its own, `actuator/server/jobs.py`), else to it alone; never to the group this
    /// app is in.
    #[cfg(unix)]
    pub fn signal_group(&self, signal: libc::c_int) -> bool {
        if !self.alive() {
            return false;
        }
        let pid = self.pid as libc::pid_t;
        // SAFETY: getpgid/getpgrp read process groups; kill/killpg signal the ids just checked.
        unsafe {
            let group = libc::getpgid(pid);
            if group == pid && group != libc::getpgrp() {
                libc::killpg(group, signal) == 0
            } else {
                libc::kill(pid, signal) == 0
            }
        }
    }

    /// The processes this one started that are still running.
    #[cfg(unix)]
    pub fn children(&self) -> Vec<Process> {
        if !self.alive() {
            return Vec::new();
        }
        child_ids(self.pid).into_iter().filter_map(Process::of).collect()
    }

    /// The process a job's record names (`process.json`, `actuator/server/jobs.py`), held to the
    /// checks the server holds it to before it takes the job up or signals it (`_running`,
    /// `_is_runner`): a process runs now with the record's id and its start time as the server
    /// wrote it ([`server_start_time`]); its command line names the runner and this job's
    /// exit-code file ([`judge`], `job_id` the job folder's name); and on Linux, where start times
    /// count from boot and repeat across boots, the record's `boot_id` is this boot's. The command
    /// line is read between two looks at the same process, so it is that process's own. A
    /// process that runs but whose start time or command line could not be read (a `ps` or
    /// PowerShell call that failed or ran past its limit) cannot be confirmed. A folder whose
    /// name is not a job's id is not a job's: nothing it names is looked at.
    pub fn recorded(pid: u32, started: &str, job_id: &str, boot_id: Option<&str>) -> Recorded {
        if !is_job_id(job_id) {
            return Recorded::Other;
        }
        let Some(process) = Self::of(pid) else {
            return Recorded::Other;
        };
        match server_start_time(pid) {
            Some(now) if now == started => {}
            Some(_) => return Recorded::Other,
            None if process.alive() => return Recorded::Unsure(pid),
            None => return Recorded::Other,
        }
        if !process.alive() {
            return Recorded::Other;
        }
        let boot = if cfg!(target_os = "linux") { same_boot(boot_id, this_boot().as_deref()) } else { Some(true) };
        let line = command_line(pid);
        if !process.alive() {
            return Recorded::Other;
        }
        match judge(line.as_deref(), job_id, boot) {
            Judged::Runner => Recorded::Runner(process),
            Judged::Unsure => Recorded::Unsure(pid),
            Judged::Other => Recorded::Other,
        }
    }
}

/// What a job's record names, held to the server's checks ([`Process::recorded`]).
#[derive(Debug, PartialEq)]
pub enum Recorded {
    /// This job's runner: the shell may end it.
    Runner(Process),
    /// A process with the record's id whose start time or command line could not be read, or
    /// that holds this job's runner command on Linux with no boot in its record (a build between
    /// releases): never signalled, and named as possibly still running.
    Unsure(u32),
    /// Not this job's runner (none with that id and start time, another program, another boot):
    /// left alone.
    Other,
}

/// The module every job's runner runs (`RUNNER`, `actuator/server/jobs.py`).
const RUNNER: &[u8] = b"actuator.server.runner";

#[derive(Debug, PartialEq)]
enum Judged {
    Runner,
    Unsure,
    Other,
}

/// The decision of [`Process::recorded`] once id and start time match, the rule the server keeps
/// too (`_is_runner`, `actuator/server/jobs.py`): the process is this job's runner when `job_id`
/// is a job's id (a canonical UUID) and its command line `line` holds `actuator.server.runner`
/// and `<job_id>/exit_code` or `<job_id>\exit_code`. Nothing else of the path is compared, so how
/// a system prints a folder name that is not ASCII (macOS `ps` in the C locale escapes each such
/// byte; PowerShell writes in the console's code page) never matters. `line` is `None` where it
/// could not be read; `boot` is whether the process runs in the boot its record names (`None`:
/// the record or the system does not say; always `Some(true)` off Linux, where start times do
/// not repeat).
fn judge(line: Option<&[u8]>, job_id: &str, boot: Option<bool>) -> Judged {
    if !is_job_id(job_id) || boot == Some(false) {
        return Judged::Other;
    }
    let names_job = |line: &[u8]| {
        contains(line, RUNNER)
            && ["/", "\\"].iter().any(|sep| contains(line, format!("{job_id}{sep}exit_code").as_bytes()))
    };
    match line {
        None => Judged::Unsure,
        Some(line) if names_job(line) => {
            if boot == Some(true) {
                Judged::Runner
            } else {
                Judged::Unsure
            }
        }
        Some(_) => Judged::Other,
    }
}

/// Whether `name` is a job's id as the server makes it (`str(uuid.uuid4())`): 8-4-4-4-12
/// lowercase hexadecimal digits. A folder with any other name is not a job's.
fn is_job_id(name: &str) -> bool {
    let groups: Vec<&str> = name.split('-').collect();
    groups.len() == 5
        && groups.iter().zip([8, 4, 4, 4, 12]).all(|(group, len)| {
            group.len() == len && group.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || haystack.windows(needle.len()).any(|w| w == needle)
}

/// Whether the record's boot is this boot: `None` where either is unknown.
fn same_boot(recorded: Option<&str>, now: Option<&str>) -> Option<bool> {
    match (recorded.map(str::trim).filter(|b| !b.is_empty()), now) {
        (Some(recorded), Some(now)) => Some(recorded == now),
        _ => None,
    }
}

/// Linux: this boot's id (`/proc/sys/kernel/random/boot_id`), as the server records it
/// (`_boot_id`, `actuator/server/jobs.py`).
pub(crate) fn this_boot() -> Option<String> {
    let text = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let id = text.trim();
    (!id.is_empty()).then(|| id.to_string())
}

/// A process's command line, its arguments joined by spaces, read as the server reads it
/// (`_command_line`, `actuator/server/jobs.py`): Linux `/proc/<pid>/cmdline`; Windows
/// `Win32_Process.CommandLine` through PowerShell; macOS `ps -ww -o command=` in the fixed
/// environment ([`ps`]). `None` where it cannot be read.
fn command_line(pid: u32) -> Option<Vec<u8>> {
    if cfg!(target_os = "linux") {
        std::fs::read(format!("/proc/{pid}/cmdline")).ok().and_then(|raw| proc_command_line(&raw))
    } else if cfg!(windows) {
        let filter = format!("(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine");
        let mut powershell = crate::install::command("powershell");
        powershell.args(["-NoProfile", "-NonInteractive", "-Command", &filter]);
        let line = output_within(powershell, POWERSHELL_LIMIT)?.trim_ascii().to_vec();
        (!line.is_empty()).then_some(line)
    } else {
        let line = ps(&["-ww", "-o", "command=", "-p", &pid.to_string()])?.trim_ascii().to_vec();
        (!line.is_empty()).then_some(line)
    }
}

/// `/proc/<pid>/cmdline` (arguments each ended by a NUL) as one line, the arguments joined by
/// spaces; `None` for an empty one (a process that has ended or holds no arguments).
fn proc_command_line(raw: &[u8]) -> Option<Vec<u8>> {
    let words: Vec<&[u8]> = raw.split(|&b| b == 0).filter(|w| !w.is_empty()).collect();
    (!words.is_empty()).then(|| words.join(&b' '))
}

/// How long a `ps` call may take, and a PowerShell one: the server's own limits (`_ps`,
/// `_command_line`, `actuator/server/jobs.py`).
const PS_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);
const POWERSHELL_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// `ps` with `arguments`, its times in UTC and its words in the C locale (`_PS_ENV`,
/// `actuator/server/jobs.py`), so what it prints never changes with the time zone or language
/// the app runs under; its output, or `None` where it failed or ran past [`PS_LIMIT`].
fn ps(arguments: &[&str]) -> Option<Vec<u8>> {
    let mut ps = std::process::Command::new("ps");
    ps.args(arguments).env("LC_ALL", "C").env("TZ", "UTC");
    output_within(ps, PS_LIMIT)
}

/// What `cmd` prints, when it ends well within `limit`; `None` where it could not start, failed,
/// or ran past the limit (it is then ended).
fn output_within(mut cmd: std::process::Command, limit: std::time::Duration) -> Option<Vec<u8>> {
    use std::io::Read;
    use std::process::Stdio;
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut out = Vec::new();
        let _ = stdout.read_to_end(&mut out);
        out
    });
    let deadline = std::time::Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            // Not collected yet, so `kill` signals this command and no other program.
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let out = reader.join().ok()?;
    status.success().then_some(out)
}

/// A process's start time in the words the server records it in (`_started`,
/// `actuator/server/jobs.py`), which must stay the same as there: on Linux the start time in
/// clock ticks after boot, on Windows the creation time, each as a decimal number (the same
/// values [`start_time`] reads); on a Mac the words after the state that `ps -o stat=,lstart=`
/// prints in the fixed environment ([`ps`]: UTC, the C locale), joined by single spaces, `None`
/// for a process that has ended.
#[cfg(not(target_os = "macos"))]
pub(crate) fn server_start_time(pid: u32) -> Option<String> {
    start_time(pid).map(|started| started.to_string())
}

#[cfg(target_os = "macos")]
pub(crate) fn server_start_time(pid: u32) -> Option<String> {
    let out = ps(&["-o", "stat=,lstart=", "-p", &pid.to_string()])?;
    let text = String::from_utf8_lossy(&out);
    let words: Vec<&str> = text.split_whitespace().collect();
    (words.len() >= 2 && !words[0].starts_with('Z')).then(|| words[1..].join(" "))
}

/// `taskkill /T /F`: the process and every process it started (a venv's `python.exe` starts the
/// interpreter as its child, and the server starts each job).
#[cfg(windows)]
pub fn kill_tree(pid: u32) -> bool {
    crate::install::command("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdin(std::process::Stdio::null())
        .output()
        .is_ok_and(|out| out.status.success())
}

/// The start time as the system keeps it (an opaque number compared for equality only); `None` for
/// no process, or one that has ended and waits to be collected.
#[cfg(target_os = "macos")]
fn start_time(pid: u32) -> Option<u64> {
    /// `SZOMB` in `<sys/proc.h>`: ended, not yet collected by its parent.
    const ENDED: u32 = 5;
    // SAFETY: proc_pidinfo fills at most `size` bytes of a zeroed proc_bsdinfo.
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let read = unsafe {
        libc::proc_pidinfo(
            pid as libc::c_int,
            libc::PROC_PIDTBSDINFO,
            0,
            (&mut info as *mut libc::proc_bsdinfo).cast(),
            size,
        )
    };
    (read == size && info.pbi_pid == pid && info.pbi_status != ENDED)
        .then(|| info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec)
}

#[cfg(target_os = "linux")]
fn start_time(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat(&stat).map(|s| s.started)
}

#[cfg(windows)]
fn start_time(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: the handle is checked, used for two queries into local values and closed.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        let mut code = 0u32;
        let running = GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) != 0
            && GetExitCodeProcess(handle, &mut code) != 0
            && code == STILL_ACTIVE as u32;
        CloseHandle(handle);
        running.then(|| (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
    }
}

#[cfg(target_os = "macos")]
fn child_ids(pid: u32) -> Vec<u32> {
    let mut ids = vec![0 as libc::pid_t; 4096];
    let bytes = (ids.len() * std::mem::size_of::<libc::pid_t>()) as libc::c_int;
    // SAFETY: the buffer holds `bytes` bytes; the call returns how many ids it wrote.
    let count = unsafe { libc::proc_listchildpids(pid as libc::pid_t, ids.as_mut_ptr().cast(), bytes) };
    ids.truncate(count.max(0) as usize);
    ids.into_iter().filter(|&id| id > 0).map(|id| id as u32).collect()
}

#[cfg(target_os = "linux")]
fn child_ids(pid: u32) -> Vec<u32> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .filter(|id| {
            std::fs::read_to_string(format!("/proc/{id}/stat"))
                .ok()
                .and_then(|stat| parse_stat(&stat))
                .is_some_and(|s| s.parent == pid)
        })
        .collect()
}

/// The fields of `/proc/<pid>/stat` read here, for a process that has not ended.
#[cfg(any(test, target_os = "linux"))]
#[derive(Debug, PartialEq)]
struct Stat {
    parent: u32,
    started: u64,
}

/// `/proc/<pid>/stat`: after the command name in parentheses (which may itself hold spaces and
/// parentheses, so the last `)` ends it) come the state (field 3), the parent (4), ... and the
/// start time (22). `None` for an ended process (state `Z` or `X`).
#[cfg(any(test, target_os = "linux"))]
fn parse_stat(stat: &str) -> Option<Stat> {
    let rest = &stat[stat.rfind(')')? + 1..];
    let fields: Vec<&str> = rest.split_whitespace().collect();
    if matches!(fields.first(), Some(&("Z" | "X" | "x"))) {
        return None;
    }
    Some(Stat { parent: fields.get(1)?.parse().ok()?, started: fields.get(19)?.parse().ok()? })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recorded process with the right id and start time is the job's runner only when its
    /// command line names the runner and this job's id before its exit-code file, and, where start
    /// times repeat across boots (Linux), the record's boot is this one; one that cannot be
    /// confirmed is never taken for the runner. The rest of the path is never compared, so a
    /// folder name macOS `ps` prints escaped (`Données` in the C locale) or Windows prints in
    /// another code page still matches. Linux's command line and boot are read as the server reads
    /// them.
    #[test]
    fn a_recorded_process_is_the_runner_only_on_every_check() {
        let id = "3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6";
        let runner = b"/env/bin/python -m actuator.server.runner /srv/Actuator/3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6/exit_code actuator train d.jsonl";
        let escaped = b"/env/bin/python -m actuator.server.runner /tmp/DonnM-CM-)es/M-CM-)tM-CM-)/3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6/exit_code actuator train";
        let windows = br#""C:\Actuator\env\python.exe" -m actuator.server.runner C:\Users\Jos?\Actuator\3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6\exit_code actuator train"#;
        let other_job = b"/env/bin/python -m actuator.server.runner /srv/Actuator/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d/exit_code actuator train";
        let no_module = b"/env/bin/python -m http.server /srv/Actuator/3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6/exit_code";
        let other_file = b"/env/bin/python -m actuator.server.runner /srv/Actuator/3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6/log";
        let forged = b"sleep 600";
        for (line, boot, judged) in [
            (Some(&runner[..]), Some(true), Judged::Runner),
            (Some(&escaped[..]), Some(true), Judged::Runner),
            (Some(&windows[..]), Some(true), Judged::Runner),
            (Some(&runner[..]), None, Judged::Unsure),
            (Some(&runner[..]), Some(false), Judged::Other),
            (Some(&other_job[..]), Some(true), Judged::Other),
            (Some(&no_module[..]), Some(true), Judged::Other),
            (Some(&other_file[..]), Some(true), Judged::Other),
            (Some(&forged[..]), Some(true), Judged::Other),
            (None, Some(true), Judged::Unsure),
            (None, Some(false), Judged::Other),
        ] {
            assert_eq!(judge(line, id, boot), judged, "{:?} {boot:?}", line.map(String::from_utf8_lossy));
        }
        // A folder whose name is not a job's id is not a job's, whatever its process runs.
        let upper = "3F3A7822-1B2C-4D5E-8F90-A1B2C3D4E5F6";
        let upper_line = b"python -m actuator.server.runner /srv/Actuator/3F3A7822-1B2C-4D5E-8F90-A1B2C3D4E5F6/exit_code";
        assert_eq!(judge(Some(&upper_line[..]), upper, Some(true)), Judged::Other);
        for name in ["", "job-1", "3f3a78221b2c4d5e8f90a1b2c3d4e5f6", "3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f", "3f3a7822-1b2c-4d5e-8f90-a1b2c3d4e5f6x", "g3f3a782-1b2c-4d5e-8f90-a1b2c3d4e5f6"] {
            assert!(!is_job_id(name), "{name:?}");
            assert_eq!(judge(None, name, Some(true)), Judged::Other, "{name:?}");
        }
        assert!(is_job_id(id));
        let boot = "6ff4f3b1-1759-42c6-a5aa-38b8153ca80d";
        assert_eq!(same_boot(Some(boot), Some(boot)), Some(true));
        assert_eq!(same_boot(Some(boot), Some("another boot")), Some(false));
        assert_eq!(same_boot(None, Some(boot)), None, "a record from before the boot was kept");
        assert_eq!(same_boot(Some(""), Some(boot)), None);
        assert_eq!(same_boot(Some(boot), None), None);
        assert_eq!(
            proc_command_line(b"/env/bin/python\0-m\0actuator.server.runner\0/a b/exit_code\0").as_deref(),
            Some(&b"/env/bin/python -m actuator.server.runner /a b/exit_code"[..])
        );
        assert_eq!(proc_command_line(b""), None);
    }

    #[test]
    fn linux_stat_is_read_past_a_command_name_with_spaces_and_parentheses() {
        let line = "4242 (python (serve) x) S 17 4242 4242 0 -1 4194560 100 0 0 0 5 3 0 0 20 0 3 0 987654 1 2";
        assert_eq!(parse_stat(line), Some(Stat { parent: 17, started: 987654 }));
        let ended = "4242 (python) Z 17 4242 4242 0 -1 4194560 100 0 0 0 5 3 0 0 20 0 3 0 987654 1 2";
        assert_eq!(parse_stat(ended), None);
    }

    /// A process is known by its start time: one that has ended is never taken for alive, and its
    /// children are found while it runs.
    #[cfg(unix)]
    #[test]
    fn a_process_is_known_by_its_start_time_and_its_children_are_found() {
        let me = Process::of(std::process::id()).expect("this process");
        assert!(me.alive());
        let mut child = std::process::Command::new("sleep").arg("30").spawn().expect("spawn sleep");
        let seen = Process::of(child.id()).expect("the child");
        assert!(me.children().contains(&seen), "the child was not found");
        assert!(seen.kill());
        let _ = child.wait();
        assert!(!seen.alive());
        assert!(!seen.kill(), "an ended process was signalled");
    }
}
