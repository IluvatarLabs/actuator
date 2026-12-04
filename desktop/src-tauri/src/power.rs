//! Cross-platform idle-sleep inhibition while training or export jobs are active.

#[cfg(not(target_os = "windows"))]
use std::process::{Child, Command, Stdio};

pub struct SleepGuard {
    active: bool,
    #[cfg(not(target_os = "windows"))]
    helper: Option<Child>,
}

impl Default for SleepGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl SleepGuard {
    pub fn new() -> Self {
        Self {
            active: false,
            #[cfg(not(target_os = "windows"))]
            helper: None,
        }
    }

    pub fn set_active(&mut self, prevent_sleep: bool) {
        if self.active == prevent_sleep {
            return;
        }
        self.active = prevent_sleep;

        #[cfg(target_os = "macos")]
        {
            self.stop_helper();
            if prevent_sleep {
                let pid = std::process::id().to_string();
                self.helper = Command::new("caffeinate")
                    .args(["-i", "-w", &pid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .ok();
            }
        }

        #[cfg(target_os = "linux")]
        {
            self.stop_helper();
            if prevent_sleep {
                self.helper = Command::new("systemd-inhibit")
                    .args([
                        "--what=idle",
                        "--who=Actuator",
                        "--why=Active model training job",
                        "--mode=block",
                        "sleep",
                        "infinity",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .ok();
            }
        }

        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::System::Power::{
                SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED,
            };
            unsafe {
                if prevent_sleep {
                    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
                } else {
                    SetThreadExecutionState(ES_CONTINUOUS);
                }
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn stop_helper(&mut self) {
        if let Some(mut child) = self.helper.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for SleepGuard {
    fn drop(&mut self) {
        self.set_active(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_guard_starts_inactive_and_disabling_is_idempotent() {
        let mut guard = SleepGuard::new();
        assert!(!guard.active);
        guard.set_active(false);
        assert!(!guard.active);
    }
}
