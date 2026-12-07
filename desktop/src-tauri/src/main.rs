#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs


fn main() {
    // The keep-awake helper the app starts for a run: no window, no app (`power.rs`).
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|first| first == actuator_desktop_lib::KEEP_AWAKE) {
        std::process::exit(actuator_desktop_lib::keep_awake(&args[1..]));
    }
    actuator_desktop_lib::run();
}
