//! Actuator Desktop Tauri 2 application lifecycle.
//!
//! Coordinates single-instance locking, managed backend startup + auto-token handshake,
//! native menus, system tray keep-running-on-close while training runs are active or queued,
//! macOS Dock reopen, live status updates, and idle-sleep prevention.

mod backend;
mod power;

use backend::{ActiveJobCounts, BackendManager, ServerInfo};
use power::SleepGuard;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, State, WindowEvent};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

const GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(2500);
const LIVE_CHECK_TIMEOUT: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseAction {
    AllowClose,
    HideToBackground,
}

struct AppState {
    backend: BackendManager,
    active_jobs: Arc<Mutex<ActiveJobCounts>>,
    quitting: Arc<AtomicBool>,
    confirm_open: Arc<AtomicBool>,
}

#[tauri::command]
fn get_platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

#[tauri::command]
fn get_server_info(state: State<'_, AppState>) -> ServerInfo {
    state.backend.info()
}

#[tauri::command]
fn restart_backend(app: AppHandle, state: State<'_, AppState>) {
    state.backend.restart_async(app);
}

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn decide_window_close(counts: ActiveJobCounts, quitting: bool, is_macos: bool) -> CloseAction {
    if quitting {
        return CloseAction::AllowClose;
    }
    if counts.total() > 0 || is_macos {
        CloseAction::HideToBackground
    } else {
        CloseAction::AllowClose
    }
}

fn format_active_jobs_warning(counts: ActiveJobCounts) -> String {
    match (counts.running, counts.queued) {
        (1, 0) => "1 training run is currently active. Quitting Actuator will stop the run before it finishes. Close the window instead to keep training in the background.".to_string(),
        (r, 0) => format!("{r} training runs are currently active. Quitting Actuator will stop them before they finish. Close the window instead to keep training in the background."),
        (0, 1) => "1 training run is waiting in the queue. Quitting Actuator will cancel it.".to_string(),
        (0, q) => format!("{q} training runs are waiting in the queue. Quitting Actuator will cancel them."),
        (1, 1) => "1 training run is active and 1 more is queued. Quitting Actuator will stop the active run and clear the queue.".to_string(),
        (r, q) => format!("{r} training run(s) are active and {q} queued. Quitting Actuator will stop active runs and clear the queue."),
    }
}

fn format_window_title(counts: ActiveJobCounts) -> String {
    match (counts.running, counts.queued) {
        (0, 0) => "Actuator".to_string(),
        (r, 0) => format!("Actuator — Training ({r} active)"),
        (0, q) => format!("Actuator — {q} queued"),
        (r, q) => format!("Actuator — Training ({r} active, {q} queued)"),
    }
}

fn format_tray_status(counts: ActiveJobCounts) -> String {
    match (counts.running, counts.queued) {
        (0, 0) => "Idle — no active runs".to_string(),
        (1, 0) => "Training — 1 active run".to_string(),
        (r, 0) => format!("Training — {r} active runs"),
        (0, 1) => "1 run queued".to_string(),
        (0, q) => format!("{q} runs queued"),
        (r, q) => format!("Training — {r} active, {q} queued"),
    }
}

fn format_tray_tooltip(counts: ActiveJobCounts) -> String {
    match (counts.running, counts.queued) {
        (0, 0) => "Actuator Studio — Idle".to_string(),
        (r, 0) => format!("Actuator Studio — {r} active run(s)"),
        (0, q) => format!("Actuator Studio — {q} queued run(s)"),
        (r, q) => format!("Actuator Studio — {r} active, {q} queued"),
    }
}

/// Checks live backend job counts with a tight timeout so runs started less than 3 seconds ago
/// are never treated as idle, falling back to the cached poll value if unreachable.
fn live_active_jobs(state: &AppState) -> ActiveJobCounts {
    if let Some(fresh) = state.backend.active_job_counts_with_timeout(LIVE_CHECK_TIMEOUT) {
        *state.active_jobs.lock().unwrap() = fresh;
        return fresh;
    }
    *state.active_jobs.lock().unwrap()
}

fn perform_quit(app: &AppHandle) {
    let state = app.state::<AppState>();
    state.quitting.store(true, Ordering::SeqCst);
    // Hide the window immediately so quitting feels instantaneous on macOS/Linux/Windows.
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
    state.backend.shutdown_with_grace(GRACEFUL_SHUTDOWN_TIMEOUT);
    app.exit(0);
}

/// Confirm before stopping an active or queued training run on explicit Quit (`Cmd+Q` / Tray Quit).
fn request_safe_quit(app: &AppHandle) {
    let state = app.state::<AppState>();
    let counts = live_active_jobs(&state);
    if counts.total() == 0 {
        perform_quit(app);
        return;
    }
    if state
        .confirm_open
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    show_main_window(app);
    let handle = app.clone();
    let confirm_flag = state.confirm_open.clone();
    app.dialog()
        .message(format_active_jobs_warning(counts))
        .title("Training is still running")
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Stop & Quit".into(),
            "Keep Running".into(),
        ))
        .show(move |confirmed| {
            confirm_flag.store(false, Ordering::SeqCst);
            if confirmed {
                perform_quit(&handle);
            }
        });
}

fn build_tray(app: &AppHandle) -> tauri::Result<MenuItem<tauri::Wry>> {
    let show_item =
        MenuItem::with_id(app, "tray_show", "Show Actuator Studio", true, None::<&str>)?;
    let status_item = MenuItem::with_id(
        app,
        "tray_status",
        format_tray_status(ActiveJobCounts::default()),
        false,
        None::<&str>,
    )?;
    let quit_item = MenuItem::with_id(app, "tray_quit", "Quit Actuator", true, None::<&str>)?;
    let tray_menu = Menu::with_items(
        app,
        &[
            &show_item,
            &status_item,
            &PredefinedMenuItem::separator(app)?,
            &quit_item,
        ],
    )?;

    let mut builder = TrayIconBuilder::with_id("actuator-tray")
        .menu(&tray_menu)
        .tooltip(format_tray_tooltip(ActiveJobCounts::default()))
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray_show" => show_main_window(app),
            "tray_quit" => request_safe_quit(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    let _ = builder.build(app)?;
    Ok(status_item)
}

fn build_app_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let new_project =
        MenuItem::with_id(app, "new_project", "New Training Run", true, Some("CmdOrCtrl+N"))?;
    let command_palette =
        MenuItem::with_id(app, "command_palette", "Quick Search…", true, Some("CmdOrCtrl+K"))?;
    let toggle_sidebar =
        MenuItem::with_id(app, "toggle_sidebar", "Toggle Sidebar", true, Some("CmdOrCtrl+B"))?;
    let toggle_inspector = MenuItem::with_id(
        app,
        "toggle_inspector",
        "Toggle Inspector",
        true,
        Some("Alt+CmdOrCtrl+0"),
    )?;
    let compare_runs =
        MenuItem::with_id(app, "compare_runs", "Compare Runs", true, Some("CmdOrCtrl+D"))?;
    let stage_setup = MenuItem::with_id(app, "stage_setup", "Setup", true, Some("CmdOrCtrl+1"))?;
    let stage_training =
        MenuItem::with_id(app, "stage_training", "Training", true, Some("CmdOrCtrl+2"))?;
    let stage_results =
        MenuItem::with_id(app, "stage_results", "Verdict", true, Some("CmdOrCtrl+3"))?;
    let stage_chat = MenuItem::with_id(app, "stage_chat", "Chat", true, Some("CmdOrCtrl+4"))?;
    let stage_export = MenuItem::with_id(app, "stage_export", "Export", true, Some("CmdOrCtrl+5"))?;
    let show_models =
        MenuItem::with_id(app, "show_models", "Starting Models", true, None::<&str>)?;
    let show_addons = MenuItem::with_id(app, "show_addons", "Add-ons", true, None::<&str>)?;
    let show_server =
        MenuItem::with_id(app, "show_server", "Hardware & Remote…", true, Some("CmdOrCtrl+,"))?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Actuator", true, Some("CmdOrCtrl+Q"))?;

    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;

    let view_menu = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &command_palette,
            &PredefinedMenuItem::separator(app)?,
            &toggle_sidebar,
            &toggle_inspector,
            &PredefinedMenuItem::separator(app)?,
            &compare_runs,
        ],
    )?;

    let go_menu = Submenu::with_items(
        app,
        "Go",
        true,
        &[
            &stage_setup,
            &stage_training,
            &stage_results,
            &stage_chat,
            &stage_export,
            &PredefinedMenuItem::separator(app)?,
            &show_models,
            &show_addons,
            &show_server,
        ],
    )?;

    let window_menu = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    #[cfg(target_os = "macos")]
    {
        let app_menu = Submenu::with_items(
            app,
            "Actuator",
            true,
            &[
                &PredefinedMenuItem::about(app, Some("About Actuator"), None)?,
                &PredefinedMenuItem::separator(app)?,
                &show_server,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::hide(app, None)?,
                &PredefinedMenuItem::hide_others(app, None)?,
                &PredefinedMenuItem::show_all(app, None)?,
                &PredefinedMenuItem::separator(app)?,
                &quit_item,
            ],
        )?;
        let file_menu = Submenu::with_items(
            app,
            "File",
            true,
            &[
                &new_project,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::close_window(app, None)?,
            ],
        )?;
        Menu::with_items(
            app,
            &[
                &app_menu,
                &file_menu,
                &edit_menu,
                &view_menu,
                &go_menu,
                &window_menu,
            ],
        )
    }

    #[cfg(not(target_os = "macos"))]
    {
        let file_menu = Submenu::with_items(
            app,
            "File",
            true,
            &[
                &new_project,
                &PredefinedMenuItem::separator(app)?,
                &show_server,
                &PredefinedMenuItem::separator(app)?,
                &quit_item,
            ],
        )?;
        Menu::with_items(
            app,
            &[&file_menu, &edit_menu, &view_menu, &go_menu, &window_menu],
        )
    }
}

fn page_runtime_script() -> String {
    let plat = get_platform();
    format!(
        "window.__ACTUATOR_DESKTOP__ = {{ platform: '{plat}' }}; \
         document.documentElement.dataset.desktop = '{plat}'; \
         if (!window.__ACTUATOR_DROP_GUARD__) {{ \
           window.__ACTUATOR_DROP_GUARD__ = true; \
           window.addEventListener('dragover', function(e) {{ e.preventDefault(); }}); \
           window.addEventListener('drop', function(e) {{ e.preventDefault(); }}); \
         }}"
    )
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend = BackendManager::new();
    let active_jobs = Arc::new(Mutex::new(ActiveJobCounts::default()));
    let quitting = Arc::new(AtomicBool::new(false));
    let confirm_open = Arc::new(AtomicBool::new(false));

    let backend_for_exit = backend.clone();
    let quitting_for_close = quitting.clone();
    let quitting_for_exit = quitting.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            show_main_window(app);
        }))
        .manage(AppState {
            backend: backend.clone(),
            active_jobs: active_jobs.clone(),
            quitting: quitting.clone(),
            confirm_open: confirm_open.clone(),
        })
        .invoke_handler(tauri::generate_handler![
            get_platform,
            get_server_info,
            restart_backend
        ])
        .on_page_load(|window, _payload| {
            let _ = window.eval(page_runtime_script());
        })
        .setup(move |app| {
            let handle = app.handle().clone();
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.eval(page_runtime_script());
            }
            if let Ok(menu) = build_app_menu(&handle) {
                let _ = app.set_menu(menu);
            }
            let tray_status_item = build_tray(&handle).ok();

            app.on_menu_event(|app, event| {
                let id = event.id().as_ref();
                if id == "quit" {
                    request_safe_quit(app);
                    return;
                }
                if id.starts_with("tray_") {
                    return;
                }
                show_main_window(app);
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.eval(format!(
                        "window.dispatchEvent(new CustomEvent('actuator:menu', {{ detail: '{id}' }}));"
                    ));
                }
            });

            // Start managed backend + first-launch bootstrapper in background thread.
            backend.start_async(handle.clone());

            // Background watcher: polls active/queued jobs for sleep prevention, tray status,
            // and live window title.
            let watcher_backend = backend.clone();
            let watcher_jobs = active_jobs.clone();
            let watcher_quitting = quitting.clone();
            let watcher_handle = handle.clone();
            std::thread::spawn(move || {
                let mut sleep_guard = SleepGuard::new();
                let mut prev = ActiveJobCounts::default();
                while !watcher_quitting.load(Ordering::Relaxed) {
                    let counts = watcher_backend.active_job_counts();
                    *watcher_jobs.lock().unwrap() = counts;
                    sleep_guard.set_active(counts.total() > 0);
                    if counts != prev {
                        prev = counts;
                        if let Some(win) = watcher_handle.get_webview_window("main") {
                            let _ = win.set_title(&format_window_title(counts));
                        }
                        if let Some(ref item) = tray_status_item {
                            let _ = item.set_text(format_tray_status(counts));
                        }
                        if let Some(tray) = watcher_handle.tray_by_id("actuator-tray") {
                            let _ = tray.set_tooltip(Some(format_tray_tooltip(counts)));
                        }
                    }
                    std::thread::sleep(Duration::from_secs(3));
                }
                sleep_guard.set_active(false);
            });

            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let is_quitting = quitting_for_close.load(Ordering::Relaxed);
                let counts = if is_quitting {
                    ActiveJobCounts::default()
                } else {
                    live_active_jobs(&window.app_handle().state::<AppState>())
                };
                if decide_window_close(counts, is_quitting, cfg!(target_os = "macos"))
                    == CloseAction::HideToBackground
                {
                    // Keep training running in the background (accessible via system tray / Dock).
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Actuator desktop application");

    app.run(move |handle, event| match event {
        #[cfg(target_os = "macos")]
        RunEvent::Reopen {
            has_visible_windows,
            ..
        } => {
            if !has_visible_windows {
                show_main_window(handle);
            }
        }
        RunEvent::ExitRequested { api, .. } => {
            if !quitting_for_exit.load(Ordering::Relaxed) {
                let counts = live_active_jobs(&handle.state::<AppState>());
                if counts.total() > 0 {
                    api.prevent_exit();
                    request_safe_quit(handle);
                    return;
                }
                quitting_for_exit.store(true, Ordering::SeqCst);
                if let Some(win) = handle.get_webview_window("main") {
                    let _ = win.hide();
                }
                backend_for_exit.shutdown_with_grace(GRACEFUL_SHUTDOWN_TIMEOUT);
            }
        }
        RunEvent::Exit => {
            backend_for_exit.shutdown_with_grace(GRACEFUL_SHUTDOWN_TIMEOUT);
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_warning_titles_and_tray_strings_handle_running_and_queued_jobs() {
        assert_eq!(
            format_window_title(ActiveJobCounts { running: 0, queued: 0 }),
            "Actuator"
        );
        assert_eq!(
            format_window_title(ActiveJobCounts { running: 1, queued: 0 }),
            "Actuator — Training (1 active)"
        );
        assert_eq!(
            format_window_title(ActiveJobCounts { running: 1, queued: 2 }),
            "Actuator — Training (1 active, 2 queued)"
        );
        assert_eq!(
            format_tray_status(ActiveJobCounts { running: 0, queued: 0 }),
            "Idle — no active runs"
        );
        assert_eq!(
            format_tray_status(ActiveJobCounts { running: 1, queued: 0 }),
            "Training — 1 active run"
        );
        assert_eq!(
            format_tray_status(ActiveJobCounts { running: 2, queued: 1 }),
            "Training — 2 active, 1 queued"
        );
        assert_eq!(
            format_tray_tooltip(ActiveJobCounts { running: 1, queued: 0 }),
            "Actuator Studio — 1 active run(s)"
        );
        let warn = format_active_jobs_warning(ActiveJobCounts { running: 1, queued: 1 });
        assert!(warn.contains("1 training run is active"));
        assert!(warn.contains("1 more is queued"));
    }

    #[test]
    fn window_close_hides_to_background_when_active_and_respects_platform_when_idle() {
        let idle = ActiveJobCounts { running: 0, queued: 0 };
        let running = ActiveJobCounts { running: 1, queued: 0 };
        let queued = ActiveJobCounts { running: 0, queued: 1 };

        // Active or queued jobs ALWAYS hide to background so training continues (all OSes).
        assert_eq!(decide_window_close(running, false, false), CloseAction::HideToBackground);
        assert_eq!(decide_window_close(running, false, true), CloseAction::HideToBackground);
        assert_eq!(decide_window_close(queued, false, false), CloseAction::HideToBackground);
        assert_eq!(decide_window_close(queued, false, true), CloseAction::HideToBackground);

        // Idle window hides on macOS (Dock/tray reopen), closes cleanly on Linux/Windows.
        assert_eq!(decide_window_close(idle, false, true), CloseAction::HideToBackground);
        assert_eq!(decide_window_close(idle, false, false), CloseAction::AllowClose);

        // Explicit quit always allows window close.
        assert_eq!(decide_window_close(running, true, true), CloseAction::AllowClose);
        assert_eq!(decide_window_close(idle, true, true), CloseAction::AllowClose);
    }
}
