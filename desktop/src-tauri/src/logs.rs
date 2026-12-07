// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

//! The logs the shell writes (the install's and the server's): created readable only by the
//! person, and read back with every key removed before anything of them reaches the window.

use regex::Regex;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;

const REMOVED: &str = "<key removed>";

/// Opens `path` for writing, emptied, readable and writable only by the person. A file that
/// already exists keeps its own mode when reopened, so the mode is set again after opening.
pub fn create_private(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

/// `text` with every key removed: each of `secrets` wherever it appears, then anything shaped like
/// a key (a `token=` value, a bearer or authorization value, a `"token": "…"` field, a password in
/// a URL, a Hugging Face token). The home folder becomes `~` so a pasted report does not carry the
/// person's account name.
pub fn redact(text: &str, secrets: &[&str], home: Option<&str>) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if secret.len() >= 8 {
            out = out.replace(secret, REMOVED);
        }
    }
    for (shape, replacement) in key_shapes() {
        out = shape.replace_all(&out, *replacement).into_owned();
    }
    if let Some(home) = home.filter(|h| h.len() > 1) {
        out = out.replace(home, "~");
    }
    out
}

fn key_shapes() -> &'static [(Regex, &'static str)] {
    static SHAPES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    SHAPES.get_or_init(|| {
        [
            (r#"(?i)((?:token|key|secret|password)=|"token"\s*:\s*")[^\s&@'"]+"#, "${1}<key removed>"),
            (r#"(?i)(authorization:\s*(?:bearer\s+|basic\s+|token\s+)?)[^\s'"]+"#, "${1}<key removed>"),
            (r#"(?i)(bearer\s+)[^\s'"]+"#, "${1}<key removed>"),
            (r"(://[^/\s:@]+:)[^\s/@]+(@)", "${1}<key removed>${2}"),
            (r"\bhf_[A-Za-z0-9]{20,}", "<key removed>"),
        ]
        .into_iter()
        .map(|(pattern, replacement)| (Regex::new(pattern).expect("key pattern compiles"), replacement))
        .collect()
    })
}

/// The last `lines` non-empty lines of the file at `path`, reading at most its last 256 KiB.
pub fn tail(path: &Path, lines: usize) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(256 * 1024);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let kept: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if kept.is_empty() {
        return None;
    }
    Some(kept[kept.len().saturating_sub(lines)..].join("\n"))
}

pub fn home_dir() -> Option<String> {
    std::env::var(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .ok()
        .filter(|h| !h.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_key_survives_redaction() {
        // The sample keys are put together here, so no key-shaped text sits in the source for a
        // secret scanner to report.
        let url_key = ["AbC", "123_xyz.Q"].join("-");
        let bearer = ["s3cr3t", "value"].concat();
        let env_key = "deadbeef".repeat(2);
        let json_key = ["json", "key", "123"].concat();
        let password = ["hunter", "2"].concat();
        let hub_key = ["hf_", "abcdefghijklmnopqrstuvwx"].concat();
        let served = "0123456789abcdef".repeat(2);
        let line = format!(
            "actuator serve: or paste this address into a browser (it holds this server's key, so \
             keep it to yourself): http://127.0.0.1:5555/?token={url_key} Authorization: Bearer \
             {bearer} ACTUATOR_SERVER_TOKEN={env_key} {{\"token\": \"{json_key}\"}} \
             https://user:{password}@example.com/simple {hub_key} {served}"
        );
        let out = redact(&line, &[served.as_str()], Some("/srv/someone"));
        for key in [&url_key, &bearer, &env_key, &json_key, &password, &hub_key, &served] {
            assert!(!out.contains(key.as_str()), "{key} survived: {out}");
        }
        assert!(out.contains("http://127.0.0.1:5555/?token=<key removed>"));
    }
}
